use super::*;

fn vector_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fl/manifest-v1")
}

fn vector() -> (Vec<u8>, Vec<u8>, serde_json::Value) {
    let d = vector_dir();
    let m = std::fs::read(d.join(MANIFEST_FILE)).expect("manifest");
    let r = std::fs::read(d.join(ROWS_FILE)).expect("rows");
    let v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(d.join("vector.json")).expect("vector"))
            .expect("vector json");
    (m, r, v)
}

/// A small deterministic generator (xorshift64*), so property cases replay exactly.
struct Gen(u64);

impl Gen {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn text(&mut self) -> String {
        let alphabet = "abcdefghijklmnopqrstuvwxyz \"\\\u{e9}\u{2192}0123456789";
        let chars: Vec<char> = alphabet.chars().collect();
        (0..1 + self.below(40))
            .map(|_| chars[self.below(chars.len())])
            .collect()
    }
}

/// Build a manifest and rows the way core does: compact serde_json, fixed field order, one row
/// per line, each line ending in `\n`.
fn build(g: &mut Gen, data_class: &str) -> (Vec<u8>, Vec<u8>) {
    let n_sources = 1 + g.below(3);
    let n_rows = 1 + g.below(12);
    let mut rows = Vec::new();
    let mut per_source = vec![0u32; n_sources];
    for _ in 0..n_rows {
        let s = g.below(n_sources);
        per_source[s] += 1;
        let line = serde_json::json!({"source": format!("s-{}", s + 1), "data": {"text": g.text()}});
        rows.extend_from_slice(serde_json::to_string(&line).expect("row").as_bytes());
        rows.push(b'\n');
    }
    let sources = (0..n_sources)
        .map(|i| SourceRecord {
            id: format!("s-{}", i + 1),
            kind: SourceKind::Folder,
            locator: format!("notes/{i}.md"),
            fetched_at_ms: 1,
            content_sha256: super::super::hex0x(&sha256(&[i as u8])),
            license: LicenseRecord {
                id: None,
                basis: LicenseBasis::Unknown,
                evidence: None,
            },
            robots: RobotsVerdict::NotApplicable,
            tos_class: TosClass::NotApplicable,
            consent_ref: "c-1".into(),
            collector_version: "citrate-core-dataset-store/1".into(),
            untrusted: false,
            rows: per_source[i],
        })
        .collect();
    let m = Manifest {
        schema: MANIFEST_SCHEMA.into(),
        dataset: format!("ds-{:016x}", g.next()),
        name: g.text(),
        data_class: data_class.into(),
        version: 1 + g.below(5) as u32,
        prev: super::super::hex0x(&[0u8; 32]),
        created_at_ms: g.next() >> 20,
        privacy_label: PrivacyLabel::Private,
        contains_personal_data: false,
        license: None,
        sources,
        rows: n_rows as u32,
        content_hash: super::super::hex0x(&sha256(&rows)),
        pii_scan: None,
        derived_by: vec![],
        consent: vec!["c-1".into()],
        untrusted: false,
        published_prev: None,
        written_by: "citrate-core/test".into(),
    };
    (serde_json::to_vec(&m).expect("manifest"), rows)
}

#[test]
fn the_shared_vector_verifies_to_its_committed_hashes() {
    let (m, r, v) = vector();
    let got = verify(&m, &r).expect("the shared vector verifies");
    assert_eq!(
        super::super::hex0x(&got.content_hash),
        v["contentHash"].as_str().expect("contentHash")
    );
    assert_eq!(
        super::super::hex0x(&got.manifest_hash),
        v["manifestHash"].as_str().expect("manifestHash")
    );
    assert_eq!(got.data_class, v["dataClass"].as_str().expect("dataClass"));
    assert_eq!(got.dataset, v["dataset"].as_str().expect("dataset"));
    assert_eq!(u64::from(got.version), v["version"].as_u64().expect("version"));
    assert_eq!(u64::from(got.rows), v["rows"].as_u64().expect("rows"));
}

#[test]
fn manifest_v1_hash_checked() {
    let (m, r, _) = vector();
    // One changed byte in the rows: the contentHash no longer matches.
    let mut changed = r.clone();
    changed[20] ^= 0x01;
    let e = verify(&m, &changed).expect_err("changed rows");
    assert!(e.contains("contentHash"), "{e}");
    // A row added or removed.
    let mut more = r.clone();
    more.extend_from_slice(b"{\"source\":\"s-1\",\"data\":{}}\n");
    assert!(verify(&m, &more).expect_err("added").contains("contentHash"));
    let fewer = &r[..r.len() - 1];
    assert!(verify(&m, fewer).expect_err("cut").contains("contentHash"));
    // Rows of another version.
    assert!(verify(&m, b"").is_err());
}

#[test]
fn rows_must_match_the_manifest_in_count_and_source() {
    let mut g = Gen(7);
    let (m, r) = build(&mut g, "orchard-notes");
    let mut parsed = parse_manifest(&m).expect("parse");
    // A row naming a source the manifest does not list.
    let bad_rows = b"{\"source\":\"s-99\",\"data\":{}}\n".to_vec();
    parsed.content_hash = super::super::hex0x(&sha256(&bad_rows));
    parsed.rows = 1;
    let m2 = serde_json::to_vec(&parsed).expect("ser");
    assert!(verify(&m2, &bad_rows)
        .expect_err("unknown source")
        .contains("not in the manifest"));
    // The count disagrees.
    let mut p3 = parse_manifest(&m).expect("parse");
    p3.rows += 1;
    let m3 = serde_json::to_vec(&p3).expect("ser");
    assert!(verify(&m3, &r).expect_err("count").contains("rows"));
    // A row that is not a {"source","data"} object.
    let odd = b"{\"source\":\"s-1\",\"data\":{},\"extra\":1}\n".to_vec();
    let mut p4 = parse_manifest(&m).expect("parse");
    p4.content_hash = super::super::hex0x(&sha256(&odd));
    p4.rows = 1;
    let m4 = serde_json::to_vec(&p4).expect("ser");
    assert!(verify(&m4, &odd)
        .expect_err("extra field")
        .contains("not a dataset row"));
}

#[test]
fn the_manifest_is_parsed_strictly_and_in_one_form() {
    let (m, r, _) = vector();
    let text = std::str::from_utf8(&m).expect("utf8");
    // Pretty-printed: the same fields, another form.
    let v: serde_json::Value = serde_json::from_slice(&m).expect("json");
    let pretty = serde_json::to_vec_pretty(&v).expect("pretty");
    assert!(verify(&pretty, &r)
        .expect_err("pretty")
        .contains("canonical"));
    // An unknown field, at the top and inside a source.
    let extra = text.replacen("{\"schema\"", "{\"extra\":1,\"schema\"", 1);
    assert!(verify(extra.as_bytes(), &r).is_err());
    let extra_src = text.replacen("\"untrusted\":false,\"rows\":2", "\"untrusted\":false,\"rows\":2,\"x\":0", 1);
    assert_ne!(extra_src, text);
    assert!(verify(extra_src.as_bytes(), &r).is_err());
    // A duplicate field.
    let dup = text.replacen("{\"schema\"", "{\"rows\":3,\"schema\"", 1);
    assert!(verify(dup.as_bytes(), &r).is_err());
    // Another schema.
    let v2 = text.replacen("manifest.v1", "manifest.v2", 1);
    assert!(verify(v2.as_bytes(), &r)
        .expect_err("schema")
        .contains("schema"));
    // A malformed data class or dataset id.
    let class = text.replacen("\"orchard-notes\"", "\"Orchard Notes\"", 1);
    assert!(verify(class.as_bytes(), &r).is_err());
    let id = text.replacen("ds-0123456789abcdef", "ds-0123456789ABCDEF", 1);
    assert!(verify(id.as_bytes(), &r).is_err());
    // Not JSON at all.
    assert!(verify(b"\xff\xfe", &r).is_err());
}

/// Property: every manifest built the way core builds one verifies, and its hashes are the
/// SHA-256 of the rows and the keccak256 of the manifest bytes.
#[test]
fn property_core_shaped_versions_verify() {
    let mut g = Gen(0x5eed_0001);
    for _ in 0..256 {
        let (m, r) = build(&mut g, "orchard-notes");
        let v = verify(&m, &r).expect("a core-shaped version verifies");
        assert_eq!(v.content_hash, sha256(&r));
        assert_eq!(v.manifest_hash, keccak(&[m.as_slice()]));
        assert_eq!(v.data_class, "orchard-notes");
    }
}

/// Property: any single-byte change to the rows is refused.
#[test]
fn property_any_changed_row_byte_is_refused() {
    let mut g = Gen(0x5eed_0002);
    for _ in 0..256 {
        let (m, mut r) = build(&mut g, "orchard-notes");
        let i = g.below(r.len());
        let bit = 1u8 << g.below(8);
        r[i] ^= bit;
        assert!(verify(&m, &r).is_err(), "byte {i} bit {bit} accepted");
    }
}

/// Property: any change to the manifest's contentHash is refused.
#[test]
fn property_any_changed_content_hash_is_refused() {
    let mut g = Gen(0x5eed_0003);
    for _ in 0..256 {
        let (m, r) = build(&mut g, "orchard-notes");
        let mut p = parse_manifest(&m).expect("parse");
        let mut h = [0u8; 32];
        h.copy_from_slice(&sha256(&r));
        h[g.below(32)] ^= 1u8 << g.below(8);
        p.content_hash = super::super::hex0x(&h);
        let m2 = serde_json::to_vec(&p).expect("ser");
        assert!(verify(&m2, &r).is_err());
    }
}

#[test]
fn data_class_and_id_rules_follow_core() {
    for ok in ["notes", "orchard-notes", "a", "hermes-conversations", "x1-2"] {
        assert!(valid_data_class(ok), "{ok}");
    }
    let long = "a".repeat(49);
    for bad in ["", "-a", "a-", "Notes", "a_b", "a b", long.as_str()] {
        assert!(!valid_data_class(bad), "{bad:?}");
    }
    assert!(valid_dataset_id("ds-0123456789abcdef"));
    assert!(!valid_dataset_id("ds-0123456789abcde"));
    assert!(!valid_dataset_id("dx-0123456789abcdef"));
    assert!(is_hash(&format!("0x{}", "ab".repeat(32))));
    assert!(!is_hash(&format!("0x{}", "AB".repeat(32))));
}

/// Mutation-testing pass: each rule below had no test that failed when it was removed.
#[test]
fn version_zero_a_malformed_prev_and_an_empty_version_are_refused() {
    let mut g = Gen(0x5eed_0004);
    let (m, r) = build(&mut g, "orchard-notes");
    let base = parse_manifest(&m).expect("parse");

    let mut v0 = base.clone();
    v0.version = 0;
    let e = verify(&serde_json::to_vec(&v0).expect("ser"), &r).expect_err("version 0");
    assert!(e.contains("version"), "{e}");

    let mut prev = base.clone();
    prev.prev = "0x1234".into();
    let e = verify(&serde_json::to_vec(&prev).expect("ser"), &r).expect_err("short prev");
    assert!(e.contains("prev"), "{e}");

    let mut empty = base;
    empty.rows = 0;
    empty.content_hash = super::super::hex0x(&sha256(b""));
    let e = verify(&serde_json::to_vec(&empty).expect("ser"), b"").expect_err("no rows");
    assert!(e.contains("no rows"), "{e}");
}
