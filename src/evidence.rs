//! Bounded evidence for already-ranked hits. Never changes IDs, ranks or scores,
//! reads live files, or reverses storage redaction.
use anyhow::{bail, Result};
use rusqlite::OptionalExtension;
use crate::{query::Provenance, store::{Hit, Store}};

pub const DEFAULT_CONTEXT: usize = 1200;
pub const MAX_CONTEXT: usize = 8192;
const PREFIX_BYTES: usize = 1024 * 1024;
const MAX_CHUNKS: usize = 4096;

pub fn validate(chars: usize) -> Result<usize> {
    if chars != 0 && !(64..=MAX_CONTEXT).contains(&chars) {
        bail!("context must be 0 (compact) or 64..={MAX_CONTEXT} characters");
    }
    Ok(chars)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Context {
    pub selection: String,
    /// UTF-8 byte offsets in the indexed body, not the unredacted/current file.
    pub indexed_byte_start: usize,
    pub indexed_byte_end: usize,
    pub truncated: bool,
}

/// Called after every ranking and answerability decision, only for returned hits.
pub fn expand(store: &Store, hits: &mut [(Hit, Provenance)], query: &str,
              chars: usize, vector: Option<&[f32]>) -> Result<()> {
    validate(chars)?;
    if chars == 0 { return Ok(()); }
    let terms = crate::store::freshness::query_terms(query);
    for (hit, provenance) in hits {
        let Some((length, prefix)) = body_prefix(store, hit.id)? else { continue };
        if length == 0 { continue; }
        let keyword = provenance.ranks.contains_key("fts5")
            .then(|| keyword_match(&prefix, &hit.snippet, &terms)).flatten();
        let prefer_semantic = provenance.ranks.get("bge").is_some_and(|b|
            provenance.ranks.get("fts5").is_none_or(|f| b < f));
        let semantic = if prefer_semantic || keyword.is_none() {
            match (vector, provenance.scores.get("bge")) {
                (Some(q), Some(score)) => best_chunk(store, hit.id, q, *score)?,
                _ => None,
            }
        } else { None };
        let (anchor, selection) = if let Some(span) = semantic {
            (span, "semantic")
        } else if let Some(span) = keyword {
            (span, "keyword")
        } else {
            // A deep FTS hit may lie past the bounded prefix. Locate its literal
            // unmarked text using SQLite BLOB byte offsets, without loading the body.
            if let Some(span) = if provenance.ranks.contains_key("fts5") { deep_keyword(store, hit, &terms)? } else { None } {
                (span, "keyword")
            } else if provenance.ranks.contains_key("fts5") {
                // Do not replace known deep evidence with an unrelated document header.
                continue;
            } else {
                ((0, 0), "document")
            }
        };
        let (text, base) = if anchor.1 <= prefix.len() && prefix.is_char_boundary(anchor.0)
            && prefix.is_char_boundary(anchor.1) {
            (prefix, 0)
        } else {
            body_window(store, hit.id, anchor.0, chars)?
        };
        if let Some((snippet, start, end)) = window(&text, anchor.0.saturating_sub(base), chars) {
            let start = start + base;
            let end = end + base;
            let mut shown = snippet.to_string();
            let truncated = start > 0 || end < length;
            if start > 0 { shown.insert(0, '…'); }
            if end < length { shown.push('…'); }
            hit.snippet = shown;
            provenance.context = Some(Context { selection: selection.into(),
                indexed_byte_start: start, indexed_byte_end: end, truncated });
        }
    }
    Ok(())
}

fn body_prefix(store: &Store, id: i64) -> Result<Option<(usize, String)>> {
    let sql = format!("SELECT length(CAST(body AS BLOB)), substr(CAST(body AS BLOB),1,?2)
        FROM documents WHERE id=?1 AND valid_to IS NULL{}", crate::scope::clause("documents"));
    let row: Option<(usize, Vec<u8>)> = store.conn.query_row(&sql,
        rusqlite::params![id, PREFIX_BYTES], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
    Ok(row.map(|(n, bytes)| (n, trim_utf8(bytes, 0).0)))
}

/// A single small window even for a very large transcript. Trim partial UTF-8
/// only at the two read boundaries; offsets still refer to actual stored bytes.
fn body_window(store: &Store, id: i64, anchor: usize, chars: usize) -> Result<(String, usize)> {
    let before = chars.saturating_mul(2);
    let start = anchor.saturating_sub(before);
    let cap = chars.saturating_mul(8).saturating_add(1024);
    let bytes: Vec<u8> = store.conn.query_row(
        &format!("SELECT substr(CAST(body AS BLOB),?2,?3) FROM documents
            WHERE id=?1 AND valid_to IS NULL{}", crate::scope::clause("documents")),
        rusqlite::params![id, start + 1, cap], |r| r.get(0))?;
    Ok(trim_utf8(bytes, start))
}

fn trim_utf8(mut bytes: Vec<u8>, mut base: usize) -> (String, usize) {
    let lead = bytes.iter().take(3).take_while(|b| **b & 0xc0 == 0x80).count();
    if lead > 0 { bytes.drain(..lead); base += lead; }
    if let Err(e) = std::str::from_utf8(&bytes) {
        if e.error_len().is_none() { bytes.truncate(e.valid_up_to()); }
    }
    (String::from_utf8(bytes).unwrap_or_default(), base)
}

fn keyword_match(body: &str, snippet: &str, terms: &[String]) -> Option<(usize, usize)> {
    let needle = snippet.trim_matches('…');
    if needle.trim().is_empty() { return None; }
    let re = regex::Regex::new(&crate::store::freshness::placement_pattern(needle, terms)).ok()?;
    re.find(body).map(|m| (m.start(), m.end()))
}

fn deep_keyword(store: &Store, hit: &Hit, terms: &[String]) -> Result<Option<(usize, usize)>> {
    let raw = hit.snippet.trim_matches('…');
    if raw.trim().is_empty() { return Ok(None); }
    // Remove only bracketed query words, retaining placeholders and literal
    // Markdown brackets. The returned window is checked for freshness normally.
    let mut plain = raw.to_string();
    let bracket = regex::Regex::new(r"\[([^\[\]\r\n]+)\]")?;
    plain = bracket.replace_all(&plain, |caps: &regex::Captures| {
        let word = &caps[1];
        let marked = format!("[{word}]");
        let pattern = crate::store::freshness::placement_pattern(&marked, terms);
        if pattern != regex::escape(&marked) { word.to_string() } else { marked }
    }).into_owned();
    for needle in [plain.as_str(), raw] {
        let position: usize = store.conn.query_row(
            &format!("SELECT instr(CAST(body AS BLOB),CAST(?2 AS BLOB)) FROM documents
                WHERE id=?1 AND valid_to IS NULL{}", crate::scope::clause("documents")),
            rusqlite::params![hit.id, needle], |r| r.get(0))?;
        if position > 0 { return Ok(Some((position - 1, position - 1 + needle.len()))); }
    }
    Ok(None)
}

/// Best current chunk whose cosine agrees with the ranked resident vector.
/// Refuse stale/unhashed offsets, invalid dimensions and a truncated search that
/// did not find the scored winner. This affects evidence only, never ranking.
fn best_chunk(store: &Store, id: i64, q: &[f32], expected: f64) -> Result<Option<(usize, usize)>> {
    let mut stmt = store.conn.prepare(
        &format!("SELECT c.vec,c.dim,c.char_start,c.char_end,length(CAST(d.body AS BLOB))
            FROM bge_chunk_embeddings c JOIN documents d ON d.id=c.doc_id
            WHERE d.id=?1 AND d.valid_to IS NULL AND d.embedded_sha256 IS NOT NULL
            AND d.embedded_sha256=d.content_sha256{} ORDER BY c.chunk_index LIMIT ?2",
            crate::scope::clause("d")))?;
    let rows = stmt.query_map(rusqlite::params![id, MAX_CHUNKS], |r| Ok((r.get::<_, Vec<u8>>(0)?,
        r.get::<_, usize>(1)?, r.get::<_, Option<usize>>(2)?, r.get::<_, Option<usize>>(3)?, r.get::<_, usize>(4)?)))?;
    let mut best: Option<(f32, usize, usize)> = None;
    for row in rows {
        let (bytes, dim, start, end, length) = row?;
        let (Some(start), Some(end)) = (start, end) else { continue };
        if dim != q.len() || bytes.len() != dim * 4 || start >= end || end > length { continue; }
        let cosine = crate::bge::cosine(&crate::bge::from_bytes(&bytes), q);
        if cosine.is_finite() && best.is_none_or(|b| cosine > b.0) { best = Some((cosine,start,end)); }
    }
    Ok(best.filter(|(cos,_,_)| (*cos as f64 - expected).abs() <= 0.00001).map(|(_,s,e)| (s,e)))
}

/// One contiguous stored-text excerpt. Reserve two characters for outer
/// ellipses so even a clipped Unicode result respects the requested budget.
fn window(text: &str, anchor: usize, limit: usize) -> Option<(&str, usize, usize)> {
    if text.is_empty() || anchor > text.len() || !text.is_char_boundary(anchor) { return None; }
    let positions: Vec<usize> = text.char_indices().map(|(i,_)| i).chain([text.len()]).collect();
    let at = positions.binary_search(&anchor).ok()?;
    let budget = limit.saturating_sub(2);
    let count = positions.len() - 1;
    let mut start = at.saturating_sub(budget / 4);
    if count <= budget { start = 0; }
    let end = (start + budget).min(count);
    // Move the start to a complete line when one begins shortly before anchor.
    if let Some(n) = text[positions[start]..anchor].rfind('\n') {
        let candidate = positions[start]+n+1;
        start = positions.binary_search(&candidate).ok()?;
    }
    let end = end.max(start);
    Some((&text[positions[start]..positions[end]],positions[start],positions[end]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_bounds_and_unicode() {
        assert!(validate(0).is_ok());
        assert!(validate(63).is_err());
        assert!(validate(MAX_CONTEXT+1).is_err());
        let text = format!("{}\nGateway setting: port 43127.\nReader: background worker.\n{}", "🙂 prefix ".repeat(150), "é tail ".repeat(200));
        let at = text.find("Gateway").unwrap();
        let (shown,_,_) = window(&text,at,300).unwrap();
        assert!(shown.contains("43127") && shown.contains("background worker"));
        assert!(shown.chars().count() <= 298);
    }

    #[test]
    fn keyword_markers_keep_original_brackets_and_redactions() {
        let body = "Use [gateway] for the router. Address: [IP]. Port: 43127.";
        let terms = crate::store::freshness::query_terms("gateway address");
        let span = keyword_match(body,"Use [[gateway]] for the router. [Address]: [IP].",&terms).unwrap();
        assert_eq!(&body[span.0..span.1],"Use [gateway] for the router. Address: [IP].");
    }

    #[test]
    fn partial_utf8_read_boundaries_are_not_lossy_evidence() {
        let (s,at) = trim_utf8(vec![0x82,0xac,b'x',0xc3],100);
        assert_eq!((s,at),("x".into(),102));
    }

    #[test]
    fn nearby_answer_is_visible_with_identical_rank_and_scores() {
        let _guard = crate::query::tests::env_lock();
        let store = Store::open_at(std::path::Path::new(":memory:")).unwrap();
        let body = "# Signal gateway\n\nThe gateway is a small request router maintained for internal tooling and development automation.\n\nOperator setting: PORT=43127.\nOnly reader: background worker.\n";
        store.insert("gateway.md","Signal gateway",body,"vault").unwrap();
        store.insert("other.md","Other gateway","Unrelated gateway history.","vault").unwrap();
        let channels = vec!["fts5".into()];
        let compact = crate::query::fused_sourced(&store,None,None,"Signal gateway",5,&channels).unwrap();
        assert!(!compact[0].0.snippet.contains("43127"));
        let expanded = crate::query::fused_sourced_with_context(&store,None,None,"Signal gateway",5,&channels,1200).unwrap();
        assert!(expanded[0].0.snippet.contains("43127") && expanded[0].0.snippet.contains("background worker"));
        for ((old, p), (new, q)) in compact.iter().zip(&expanded) {
            assert_eq!((old.id,old.score),(new.id,new.score));
            let mut q = q.clone(); q.context = None;
            assert_eq!(p,&q);
        }
        let zero = crate::query::fused_sourced_with_context(&store,None,None,"Signal gateway",5,&channels,0).unwrap();
        assert_eq!(compact[0].0.snippet,zero[0].0.snippet);
    }

    #[test]
    fn semantic_winner_beyond_prefix_is_shown_and_stale_offsets_are_refused() {
        let _guard = crate::query::tests::env_lock();
        let store = Store::open_at(std::path::Path::new(":memory:")).unwrap();
        let prefix = format!("# Unrelated opening\n{}\n", "filler ".repeat(PREFIX_BYTES/7+20));
        let answer = "## Decision\nWe stopped the listener because idle polling cost 43 units each week.\n";
        let body = format!("{prefix}{answer}{}", "Afterword. ".repeat(200));
        let id = store.insert("deep.md","Long history",&body,"vault").unwrap();
        let a = crate::store::ChunkPlacement { heading_path:"Opening",char_start:0,char_end:19 };
        let b = crate::store::ChunkPlacement { heading_path:"Decision",char_start:prefix.len(),char_end:prefix.len()+answer.len() };
        assert!(store.replace_chunk_embeddings(id,2,&[(crate::bge::to_bytes(&[0.,1.]),a),(crate::bge::to_bytes(&[1.,0.]),b)],&crate::store::sha256_hex(body.as_bytes())).unwrap());
        let hit = store.hit_by_id(id).unwrap().unwrap();
        let mut p = Provenance::default(); p.ranks.insert("bge".into(),0); p.scores.insert("bge".into(),1.);
        let mut hits = vec![(hit.clone(),p.clone())];
        expand(&store,&mut hits,"why was listening stopped",1200,Some(&[1.,0.])).unwrap();
        assert!(hits[0].0.snippet.contains("idle polling cost 43"));
        assert!(hits[0].0.snippet.chars().count() <= 1200);
        assert_eq!(hits[0].1.context.as_ref().unwrap().selection,"semantic");
        assert!(hits[0].1.context.as_ref().unwrap().indexed_byte_start > PREFIX_BYTES);
        store.conn.execute("UPDATE documents SET embedded_sha256='older' WHERE id=?1",[id]).unwrap();
        let mut hits = vec![(hit,p)];
        expand(&store,&mut hits,"why",1200,Some(&[1.,0.])).unwrap();
        assert_eq!(hits[0].1.context.as_ref().unwrap().selection,"document");
    }

    #[test]
    fn freshness_checks_the_expanded_answer_and_forgives_distant_changes() {
        let _guard = crate::query::tests::env_lock();
        let store = Store::open_at(std::path::Path::new(":memory:")).unwrap();
        let body = format!("# Signal gateway\n\nA gateway for routing requests through our service.\n\nPort: 43127.\n\n{}\nDistant annotation: old.\n","Padding text. ".repeat(200));
        store.insert("gateway.md","Signal gateway",&body,"vault").unwrap();
        let hits = crate::query::fused_sourced_with_context(&store,None,None,"Signal gateway",1,&["fts5".into()],1200).unwrap();
        let snippet = &hits[0].0.snippet;
        assert!(snippet.contains("43127"));
        let terms = crate::store::freshness::query_terms("Signal gateway");
        assert_eq!(crate::store::freshness::passage_check(snippet,&body,&body.replace("43127","43128"),&terms),crate::store::freshness::PassageCheck::Absent);
        assert_eq!(crate::store::freshness::passage_check(snippet,&body,&body.replace("annotation: old","annotation: new"),&terms),crate::store::freshness::PassageCheck::Present);
    }

    #[test]
    fn deep_keyword_expansion_preserves_stored_redaction() {
        let _guard = crate::query::tests::env_lock();
        let store = Store::open_at(std::path::Path::new(":memory:")).unwrap();
        let body = format!("{}\n# Zephyr gateway\n\nAddress: [IP].\nReader: background worker.\n", "padding ".repeat(PREFIX_BYTES/8+40));
        let id = store.insert("deep.md","Distant gateway",&body,"vault").unwrap();
        let h = Hit {id,path:"deep.md".into(),title:"Gateway".into(),score:1.,snippet:"[Zephyr] [gateway]\n\nAddress: [IP].".into()};
        let mut p = Provenance::default(); p.ranks.insert("fts5".into(),0);
        let mut hits = vec![(h,p)];
        expand(&store,&mut hits,"Zephyr gateway",1200,None).unwrap();
        assert!(hits[0].0.snippet.contains("background worker") && hits[0].0.snippet.contains("[IP]"));
        assert!(hits[0].0.snippet.chars().count() <= 1200);
        assert_eq!(hits[0].1.context.as_ref().unwrap().selection,"keyword");
    }
}
