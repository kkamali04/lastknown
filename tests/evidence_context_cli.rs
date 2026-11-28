//! Evidence display, privacy and freshness against a disposable profile. No model.
use std::{path::Path, process::{Command, Output}};

fn run(home: &Path, args: &[&str]) -> Output {
    run_env(home,args,&[])
}
fn run_env(home: &Path, args: &[&str], overrides: &[(&str,&str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_recall"));
    cmd.args(args).env("HOME",home).env("USERPROFILE",home);
    for (k,_) in std::env::vars() { if k.starts_with("RECALL_") { cmd.env_remove(k); } }
    cmd.envs(overrides.iter().copied());
    cmd.output().expect("run isolated recall")
}
fn ok(home: &Path, args: &[&str]) -> String {
    let out=run(home,args);
    assert!(out.status.success(), "{args:?}: {}",String::from_utf8_lossy(&out.stderr));
    String::from_utf8(out.stdout).unwrap()
}
fn ask(home: &Path, extra: &[&str]) -> Vec<serde_json::Value> {
    let mut args=vec!["query","--no-daemon","-c","fts5","-k","5","--json"];
    args.extend(extra); args.extend(["--","Signal gateway"]);
    serde_json::from_str(&ok(home,&args)).unwrap()
}

#[test]
fn answer_context_preserves_ranking_masks_and_checks_the_shown_passage() {
    let tmp=std::env::temp_dir().join(format!("recall-evidence-cli-{}",std::process::id()));
    let home=tmp.join("home"); let vault=tmp.join("vault");
    std::fs::create_dir_all(&home).unwrap(); std::fs::create_dir_all(&vault).unwrap();
    let note=vault.join("gateway.md");
    let body=format!("# Signal gateway\n\nThe gateway is a small request router maintained for internal tooling and development automation.\n\nOperator setting: PORT=43127.\nOnly reader: background worker.\nPrivate address: 192.168.44.23.\n\n{}\nDistant appendix: violet.\n", "A separate background section. ".repeat(130));
    std::fs::write(&note,&body).unwrap();
    std::fs::write(vault.join("other.md"),"# Other gateway\nAn unrelated gateway archive.\n").unwrap();
    ok(&home,&["settings","set","vault",vault.to_str().unwrap()]);
    ok(&home,&["index"]);
    let compact=ask(&home,&["--context","0"]); let expanded=ask(&home,&[]);
    assert!(!compact[0]["snippet"].as_str().unwrap().contains("43127"));
    let shown=expanded[0]["snippet"].as_str().unwrap();
    assert!(shown.contains("43127") && shown.contains("background worker"),"{shown}");
    assert!(shown.chars().count()<=1200);
    assert!(!shown.contains("192.168.44.23") && shown.contains("[IP]"),"{shown}");
    assert!(!expanded[0]["redactions"].as_array().unwrap().is_empty());
    for (a,b) in compact.iter().zip(&expanded) {
        for key in ["id","score","rank","ranks","scores","rrf","source"] { assert_eq!(a[key],b[key],"{key}"); }
    }
    assert_eq!(expanded[0]["context"]["selection"],"keyword");
    // Editing the answer now included in the excerpt must invalidate it.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    std::fs::write(&note,body.replace("43127","43128")).unwrap();
    let changed=ask(&home,&[]);
    assert_eq!(changed[0]["stale"],true,"{changed:?}");
    assert!(changed[0]["snippet"].as_str().unwrap().contains("43127")); // indexed evidence, not silently replaced
    // A distant edit leaves this excerpt intact but retains the file-change warning.
    std::fs::write(&note,body.replace("violet","orange")).unwrap();
    let distant=ask(&home,&[]);
    assert_eq!(distant[0]["stale"],false,"{distant:?}");
    assert!(distant[0]["stale_note"].as_str().unwrap().contains("passage unchanged"));
    std::fs::remove_file(&note).unwrap();
    let deleted=ask(&home,&[]); assert_eq!(deleted[0]["deleted"],true);
    let _=std::fs::remove_dir_all(&tmp);
}

#[test]
fn invalid_context_does_not_initialize_an_index() {
    let home=std::env::temp_dir().join(format!("recall-invalid-context-{}",std::process::id()));
    for n in ["1","63","8193"] {
        let out=run(&home,&["query","--context",n,"--","x"]);
        assert!(!out.status.success());
        // Normal CLI error auditing may create its log directory; no database
        // or settings should be initialized for an invalid query budget.
        assert!(!home.join(".recall/recall.db").exists());
        assert!(!home.join(".recall/settings.json").exists());
    }
}

#[test]
fn short_and_diacritic_queries_cannot_produce_oversized_excerpts() {
    let tmp=std::env::temp_dir().join(format!("recall-fallback-budget-{}",std::process::id()));
    let home=tmp.join("home"); let vault=tmp.join("vault");
    std::fs::create_dir_all(&home).unwrap(); std::fs::create_dir_all(&vault).unwrap();
    std::fs::write(vault.join("long.md"),format!("x 港 café {}", "z".repeat(20000))).unwrap();
    ok(&home,&["settings","set","vault",vault.to_str().unwrap()]); ok(&home,&["index"]);
    for query in ["x","港","cafe"] {
        let out=run_env(&home,&["query","--no-daemon","-c","fts5","--context","64","--json","--",query],&[("RECALL_ABSTAIN","off")]);
        assert!(out.status.success());
        let hits:Vec<serde_json::Value>=serde_json::from_slice(&out.stdout).unwrap();
        // The normal query tokenizer drops one-letter subjects. Exercise the
        // unlocated one-letter FTS shape directly in evidence.rs instead.
        if query=="x" { assert!(hits.is_empty()); continue; }
        assert!(!hits.is_empty());
        assert!(hits[0]["snippet"].as_str().unwrap().chars().count()<=64);
    }
    let _=std::fs::remove_dir_all(&tmp);
}
