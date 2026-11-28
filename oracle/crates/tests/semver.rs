use semver::{BuildMetadata, Prerelease, Version, VersionReq};

#[test]
fn parse_compare_inline_and_heap_identifiers() {
    let v1 = Version::parse("1.2.3-alpha.1+build.42").unwrap();
    let v2 = Version::parse("1.2.3-alpha.2+other").unwrap();
    let v3 = Version::parse("1.2.3").unwrap();
    assert!(v1 < v2 && v2 < v3);
    assert_eq!(v1.pre, Prerelease::new("alpha.1").unwrap());
    assert_eq!(v1.build, BuildMetadata::new("build.42").unwrap());

    let long = Version::parse("2.0.0-longprerelease.identifier.12345+longbuild.metadata.98765").unwrap();
    assert_eq!(long.clone(), long);
    assert_eq!(long.pre.as_str(), "longprerelease.identifier.12345");
    assert_eq!(long.build.as_str(), "longbuild.metadata.98765");

    let req = VersionReq::parse(">=1.2.0, <2.0.0").unwrap();
    assert!(req.matches(&v3));
    assert!(!req.matches(&long));
}
