//! Stream-seeking Unix `ar` reader for `.rlib` archives.
//!
//! Rust `.rlib` files bundle rustc's multi-megabyte `lib.rmeta` alongside mires CGU object files.
//! Reading the archive through `File` + `Seek` skips symbol tables, `lib.rmeta`, and non-`MIRES\0`
//! members without reading their payloads into memory, then loads each `MIRES\0` member once into
//! a zero-copy `Arc<[u8]>` decoded via [`crate::item::read_object_shared_lazy`].

use std::fmt;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use crate::item::{read_object_shared_lazy, ReadObject};
use crate::object::{ObjectError, MAGIC};

const AR_MAGIC: &[u8; 8] = b"!<arch>\n";
const AR_HEADER_LEN: usize = 60;
const AR_HEADER_TRAILER: &[u8; 2] = b"`\n";

/// One raw `MIRES\0` object member extracted from an `.rlib` archive without reading skipped
/// members (such as `lib.rmeta` or symbol tables).
#[derive(Debug)]
pub struct RawRlibMember {
    pub name: String,
    pub bytes: Arc<[u8]>,
}

/// One decoded mires object member extracted from an `.rlib` archive.
#[derive(Debug)]
pub struct RlibMember {
    pub name: String,
    pub object: ReadObject,
}

/// Failure while streaming or decoding a `.rlib` archive.
#[derive(Debug)]
pub enum RlibReadError {
    /// Filesystem or underlying stream I/O error.
    Io(io::Error),
    /// Malformed or truncated Unix `ar` container structure.
    Archive(String),
    /// A `MIRES\0` member failed object decoding or verification.
    Object { member: String, error: ObjectError },
}

impl fmt::Display for RlibReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error reading rlib archive: {err}"),
            Self::Archive(msg) => write!(f, "corrupt rlib archive: {msg}"),
            Self::Object { member, error } => {
                write!(f, "rlib member `{member}`: {error}")
            }
        }
    }
}

impl std::error::Error for RlibReadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Archive(_) => None,
            Self::Object { error, .. } => Some(error),
        }
    }
}

impl From<io::Error> for RlibReadError {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

/// Streams a Unix `ar` `.rlib` archive at `path`, seeking past symbol tables, `lib.rmeta`, and
/// non-`MIRES\0` members without reading their payloads, and returning each `MIRES\0` member's
/// raw bytes in a zero-copy `Arc<[u8]>` in exact archive order.
///
/// Callers that decode many members across a thread pool can extract with this function and feed
/// each buffer into [`read_object_shared_lazy`].
pub fn extract_rlib_mires_members(path: &Path) -> Result<Vec<RawRlibMember>, RlibReadError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 1024, file);
    extract_rlib_mires_members_from(&mut reader)
}

/// Streams a Unix `ar` `.rlib` archive at `path`, seeking past symbol tables, `lib.rmeta`, and
/// non-`MIRES\0` members without reading their payloads, and decoding every `MIRES\0` object
/// member with zero-copy shared backing and lazy section checksum verification.
pub fn read_rlib_members(path: &Path) -> Result<Vec<RlibMember>, RlibReadError> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 1024, file);
    read_rlib_members_from(&mut reader)
}

fn read_rlib_members_from<R: Read + Seek>(
    reader: &mut R,
) -> Result<Vec<RlibMember>, RlibReadError> {
    let raw_members = extract_rlib_mires_members_from(reader)?;
    let mut members = Vec::with_capacity(raw_members.len());
    for raw in raw_members {
        let len = raw.bytes.len();
        match read_object_shared_lazy(raw.bytes, 0..len) {
            Ok(Some(object)) => members.push(RlibMember {
                name: raw.name,
                object,
            }),
            Ok(None) => {}
            Err(error) => {
                return Err(RlibReadError::Object {
                    member: raw.name,
                    error,
                });
            }
        }
    }
    Ok(members)
}

fn extract_rlib_mires_members_from<R: Read + Seek>(
    reader: &mut R,
) -> Result<Vec<RawRlibMember>, RlibReadError> {
    let file_len = reader.seek(SeekFrom::End(0))?;
    reader.seek(SeekFrom::Start(0))?;

    if file_len < AR_MAGIC.len() as u64 {
        return Err(RlibReadError::Archive(
            "archive is shorter than the 8-byte `!<arch>\\n` header".to_owned(),
        ));
    }
    let mut magic = [0u8; 8];
    read_exact_or_archive(reader, &mut magic, "archive magic header")?;
    if &magic != AR_MAGIC {
        return Err(RlibReadError::Archive(
            "archive does not start with `!<arch>\\n`".to_owned(),
        ));
    }

    let mut pos: u64 = AR_MAGIC.len() as u64;
    let mut gnu_strtab: Option<Vec<u8>> = None;
    let mut members: Vec<RawRlibMember> = Vec::new();

    while pos < file_len {
        let remaining = file_len - pos;
        if remaining < AR_HEADER_LEN as u64 {
            return Err(RlibReadError::Archive(format!(
                "truncated ar member header at offset {pos} ({remaining} bytes remaining)"
            )));
        }
        let mut header = [0u8; AR_HEADER_LEN];
        read_exact_or_archive(reader, &mut header, "ar member header")?;
        pos += AR_HEADER_LEN as u64;

        if &header[58..60] != AR_HEADER_TRAILER {
            return Err(RlibReadError::Archive(format!(
                "invalid ar member header trailer at offset {}",
                pos - AR_HEADER_LEN as u64
            )));
        }

        let size_str = std::str::from_utf8(&header[48..58])
            .map_err(|_| RlibReadError::Archive("non-UTF-8 ar member size".to_owned()))?
            .trim();
        let raw_size: u64 = size_str
            .parse()
            .map_err(|_| RlibReadError::Archive(format!("invalid ar member size `{size_str}`")))?;
        let payload_end = pos
            .checked_add(raw_size)
            .filter(|&end| end <= file_len)
            .ok_or_else(|| {
                RlibReadError::Archive(format!(
                    "ar member at offset {pos} of size {raw_size} extends past end of archive ({file_len})"
                ))
            })?;
        // Unix `ar` aligns each member header to an even offset by inserting a 1-byte `\n` pad
        // after odd-sized member bodies.
        let next_pos = if (raw_size & 1) == 1 && payload_end < file_len {
            payload_end + 1
        } else {
            payload_end
        };

        let raw_name = trim_ascii_spaces(&header[0..16]);

        // GNU extended filename table (`//`).
        if raw_name == b"//" {
            let table_len = usize::try_from(raw_size).map_err(|_| {
                RlibReadError::Archive("GNU filename table exceeds usize".to_owned())
            })?;
            let mut table = vec![0u8; table_len];
            read_exact_or_archive(reader, &mut table, "GNU extended filename table")?;
            gnu_strtab = Some(table);
            let cur = pos + raw_size;
            advance_to(reader, cur, next_pos)?;
            pos = next_pos;
            continue;
        }

        // GNU/LLVM symbol tables (`/` and `/SYM64/`): seek straight past payload.
        if raw_name == b"/" || raw_name == b"/SYM64/" {
            advance_to(reader, pos, next_pos)?;
            pos = next_pos;
            continue;
        }

        let (name, payload_len, cur_pos) = if let Some(bsd_len_bytes) =
            raw_name.strip_prefix(b"#1/")
        {
            let name_len_str = std::str::from_utf8(bsd_len_bytes)
                .map_err(|_| {
                    RlibReadError::Archive("non-UTF-8 BSD extended name length".to_owned())
                })?
                .trim();
            let name_len: usize = name_len_str.parse().map_err(|_| {
                RlibReadError::Archive(format!("invalid BSD extended name length `{name_len_str}`"))
            })?;
            if (name_len as u64) > raw_size {
                return Err(RlibReadError::Archive(format!(
                    "BSD extended filename length {name_len} exceeds member size {raw_size}"
                )));
            }
            let mut name_buf = vec![0u8; name_len];
            read_exact_or_archive(reader, &mut name_buf, "BSD extended filename")?;
            while name_buf.last() == Some(&0) {
                name_buf.pop();
            }
            let name = String::from_utf8(name_buf).map_err(|_| {
                RlibReadError::Archive("non-UTF-8 BSD extended filename".to_owned())
            })?;
            (name, raw_size - name_len as u64, pos + name_len as u64)
        } else if let Some(offset_bytes) = raw_name.strip_prefix(b"/") {
            let table = gnu_strtab.as_deref().ok_or_else(|| {
                RlibReadError::Archive(
                    "GNU extended filename reference appears before `//` table".to_owned(),
                )
            })?;
            let offset_str = std::str::from_utf8(offset_bytes)
                .map_err(|_| RlibReadError::Archive("non-UTF-8 GNU filename offset".to_owned()))?
                .trim();
            let offset: usize = offset_str.parse().map_err(|_| {
                RlibReadError::Archive(format!("invalid GNU filename offset `{offset_str}`"))
            })?;
            let name = resolve_gnu_name(table, offset)?;
            (name, raw_size, pos)
        } else {
            let stripped = raw_name.strip_suffix(b"/").unwrap_or(raw_name);
            let name = std::str::from_utf8(stripped)
                .map_err(|_| RlibReadError::Archive("non-UTF-8 ar member name".to_owned()))?
                .to_owned();
            (name, raw_size, pos)
        };

        // Skip BSD symbol tables and rustc's `lib.rmeta` without reading a byte of payload.
        if is_skipped_member(&name) || payload_len < MAGIC.len() as u64 {
            advance_to(reader, cur_pos, next_pos)?;
            pos = next_pos;
            continue;
        }

        let mut probe = [0u8; MAGIC.len()];
        read_exact_or_archive(reader, &mut probe, "ar member magic probe")?;
        let after_probe = cur_pos + MAGIC.len() as u64;
        if probe != MAGIC {
            advance_to(reader, after_probe, next_pos)?;
            pos = next_pos;
            continue;
        }

        let payload_usize = usize::try_from(payload_len).map_err(|_| {
            RlibReadError::Archive(format!(
                "member `{name}` length {payload_len} overflows usize"
            ))
        })?;
        let mut buf = vec![0u8; payload_usize];
        buf[..MAGIC.len()].copy_from_slice(&probe);
        read_exact_or_archive(reader, &mut buf[MAGIC.len()..], "mires object member")?;
        advance_to(reader, cur_pos + payload_len, next_pos)?;
        pos = next_pos;

        members.push(RawRlibMember {
            name,
            bytes: Arc::from(buf),
        });
    }

    Ok(members)
}

fn is_skipped_member(name: &str) -> bool {
    matches!(
        name,
        "lib.rmeta"
            | "/"
            | "/SYM64/"
            | "__.SYMDEF"
            | "__.SYMDEF SORTED"
            | "__.SYMDEF_64"
            | "__.SYMDEF_64 SORTED"
    )
}

fn trim_ascii_spaces(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && bytes[end - 1] == b' ' {
        end -= 1;
    }
    &bytes[..end]
}

fn resolve_gnu_name(table: &[u8], offset: usize) -> Result<String, RlibReadError> {
    let tail = table.get(offset..).ok_or_else(|| {
        RlibReadError::Archive(format!(
            "GNU extended filename offset {offset} lies outside string table (len {})",
            table.len()
        ))
    })?;
    let end = tail
        .iter()
        .position(|&b| b == b'/' || b == b'\n' || b == b'\0')
        .unwrap_or(tail.len());
    let name_bytes = &tail[..end];
    std::str::from_utf8(name_bytes)
        .map(str::to_owned)
        .map_err(|_| RlibReadError::Archive("non-UTF-8 GNU extended filename".to_owned()))
}

fn read_exact_or_archive<R: Read>(
    reader: &mut R,
    buf: &mut [u8],
    what: &str,
) -> Result<(), RlibReadError> {
    match reader.read_exact(buf) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::UnexpectedEof => {
            Err(RlibReadError::Archive(format!("truncated {what}")))
        }
        Err(err) => Err(RlibReadError::Io(err)),
    }
}

fn advance_to<R: Seek>(reader: &mut R, current: u64, target: u64) -> Result<(), RlibReadError> {
    if current == target {
        return Ok(());
    }
    let delta = target.checked_sub(current).ok_or_else(|| {
        RlibReadError::Archive(format!(
            "archive stream cursor {current} overshot target {target}"
        ))
    })?;
    if let Ok(rel) = i64::try_from(delta) {
        reader.seek(SeekFrom::Current(rel))?;
    } else {
        reader.seek(SeekFrom::Start(target))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::io::Cursor;

    use super::*;
    use crate::ident::JsName;
    use crate::item::{
        write_object, AllocShimBody, AllocatorProvider, JsItem, ObjectIdentity, SynthesizedItem,
    };
    use crate::jir::interns::Interns;
    use crate::object::{ItemKind, Linkage, SectionId};

    fn make_mires_object(crate_name: &str, item_name: &str) -> Vec<u8> {
        let item = JsItem::new_synthesized(
            JsName::new(item_name.to_owned()),
            ItemKind::Alloc,
            SynthesizedItem::AllocShim {
                params: Vec::new(),
                body: AllocShimBody::Empty,
            },
            BTreeSet::new(),
            Vec::new(),
            Linkage::internal(),
            format!("{crate_name}::{item_name}"),
        )
        .with_allocator_provider(AllocatorProvider::Default);
        write_object(
            &[item],
            crate_name,
            &ObjectIdentity::default(),
            Interns::new(),
            &BTreeMap::from([(format!("{crate_name}/lib.rs"), format!("// {item_name}\n"))]),
        )
    }

    fn append_ar_member(archive: &mut Vec<u8>, header_name: &str, payload: &[u8]) {
        assert!(
            header_name.len() <= 16,
            "header name too long: {header_name}"
        );
        let mut hdr = [b' '; AR_HEADER_LEN];
        hdr[..header_name.len()].copy_from_slice(header_name.as_bytes());
        hdr[16..17].copy_from_slice(b"0");
        hdr[28..29].copy_from_slice(b"0");
        hdr[34..35].copy_from_slice(b"0");
        hdr[40..46].copy_from_slice(b"100644");
        let size_s = payload.len().to_string();
        hdr[48..48 + size_s.len()].copy_from_slice(size_s.as_bytes());
        hdr[58..60].copy_from_slice(AR_HEADER_TRAILER);
        archive.extend_from_slice(&hdr);
        archive.extend_from_slice(payload);
        if payload.len() % 2 == 1 {
            archive.push(b'\n');
        }
    }

    /// Reader wrapper tracking every byte actually read vs seeked past.
    struct CountingReader {
        inner: Cursor<Vec<u8>>,
        bytes_read: usize,
        read_ranges: Vec<std::ops::Range<u64>>,
    }

    impl CountingReader {
        fn new(data: Vec<u8>) -> Self {
            Self {
                inner: Cursor::new(data),
                bytes_read: 0,
                read_ranges: Vec::new(),
            }
        }

        fn touched_range(&self, start: u64, end: u64) -> bool {
            self.read_ranges
                .iter()
                .any(|r| r.start < end && start < r.end)
        }
    }

    impl Read for CountingReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let start = self.inner.position();
            let n = self.inner.read(buf)?;
            if n > 0 {
                self.bytes_read += n;
                self.read_ranges.push(start..start + n as u64);
            }
            Ok(n)
        }
    }

    impl Seek for CountingReader {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.inner.seek(pos)
        }
    }

    #[test]
    fn gnu_ar_skips_rmeta_and_non_mires_and_decodes_long_and_odd_members() {
        let obj1 = make_mires_object("demo", "alpha");
        let obj2 = make_mires_object("demo", "beta");
        // Guarantee an odd-length non-mires member and also verify both even & odd alignments.
        let odd_non_mires = b"ELF\x7fodd_payload_bytes".to_vec();
        assert_eq!(odd_non_mires.len() % 2, 1);

        // Make a second MIRES object with a slightly different size to exercise multiple objects.
        let long_name_1 = "demo-0123456789abcdef.cgu_zero.rcgu.o";
        let long_name_2 = "demo-0123456789abcdef.cgu_one.rcgu.o";
        let mut strtab = Vec::new();
        let off1 = strtab.len();
        strtab.extend_from_slice(format!("{long_name_1}/\n").as_bytes());
        let off2 = strtab.len();
        strtab.extend_from_slice(format!("{long_name_2}/\n").as_bytes());

        let mut archive = AR_MAGIC.to_vec();
        // GNU symbol table `/` (should be seeked over).
        append_ar_member(&mut archive, "/", &[0u8; 64]);
        // GNU extended filename table `//`.
        append_ar_member(&mut archive, "//", &strtab);
        // Large `lib.rmeta` (1 MiB) — verify its payload bytes are NEVER read!
        let rmeta_header_start = archive.len() as u64;
        let rmeta_payload_start = rmeta_header_start + AR_HEADER_LEN as u64;
        let rmeta_payload = vec![0xCDu8; 1024 * 1024 + 3]; // odd size too!
        let rmeta_payload_end = rmeta_payload_start + rmeta_payload.len() as u64;
        append_ar_member(&mut archive, "lib.rmeta/", &rmeta_payload);
        // Non-MIRES odd-sized member.
        append_ar_member(&mut archive, "native.o/", &odd_non_mires);
        // First MIRES object with long GNU name.
        append_ar_member(&mut archive, &format!("/{off1}"), &obj1);
        // Tiny non-MIRES member (< 8 bytes).
        append_ar_member(&mut archive, "tiny/", b"abc");
        // Second MIRES object with long GNU name.
        append_ar_member(&mut archive, &format!("/{off2}"), &obj2);

        let mut counting = CountingReader::new(archive);
        let members = read_rlib_members_from(&mut counting).unwrap();

        assert!(
            !counting.touched_range(rmeta_payload_start, rmeta_payload_end),
            "lib.rmeta payload must be seeked past without reading any bytes"
        );
        assert!(
            counting.bytes_read < 64 * 1024,
            "stream reader read {} bytes from >1 MiB archive",
            counting.bytes_read
        );

        assert_eq!(members.len(), 2);
        assert_eq!(members[0].name, long_name_1);
        assert_eq!(members[0].object.items[0].name.as_str(), "alpha");
        assert_eq!(members[1].name, long_name_2);
        assert_eq!(members[1].object.items[0].name.as_str(), "beta");
        assert!(members[0].object.verify_all_sections().is_ok());
        assert!(members[1].object.verify_all_sections().is_ok());
    }

    #[test]
    fn bsd_ar_handles_symdef_sorted_and_extended_long_names() {
        let obj = make_mires_object("bsd_crate", "gamma");
        let mut archive = AR_MAGIC.to_vec();

        // BSD symbol table `__.SYMDEF SORTED` encoded with `#1/<len>` and NUL padding.
        let symdef_name = b"__.SYMDEF SORTED\0\0\0\0";
        let mut symdef_body = symdef_name.to_vec();
        symdef_body.extend_from_slice(&[0u8; 4096]);
        append_ar_member(
            &mut archive,
            &format!("#1/{}", symdef_name.len()),
            &symdef_body,
        );

        // BSD extended filename with trailing NUL alignment padding for a MIRES object.
        let long_name = "very_long_bsd_cgu_member_name_12345.rcgu.o";
        let mut padded_name = long_name.as_bytes().to_vec();
        padded_name.extend_from_slice(&[0u8, 0u8]);
        let mut bsd_member = padded_name.clone();
        bsd_member.extend_from_slice(&obj);
        append_ar_member(
            &mut archive,
            &format!("#1/{}", padded_name.len()),
            &bsd_member,
        );

        // BSD non-MIRES member with `#1/<len>`.
        let other_name = b"some_other_long_non_mires_file.o\0\0\0\0";
        let mut other_body = other_name.to_vec();
        other_body.extend_from_slice(b"not a mires object at all");
        append_ar_member(
            &mut archive,
            &format!("#1/{}", other_name.len()),
            &other_body,
        );

        let mut cursor = Cursor::new(archive);
        let members = read_rlib_members_from(&mut cursor).unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name, long_name);
        assert_eq!(members[0].object.header.crate_name, "bsd_crate");
        assert_eq!(members[0].object.items[0].name.as_str(), "gamma");
    }

    #[test]
    fn rejects_bad_magic_truncated_header_corrupt_mires_member_and_missing_file() {
        // 1. Bad archive magic.
        let mut bad = Cursor::new(b"NOT_AN_ARCHIVE".to_vec());
        assert!(matches!(
            read_rlib_members_from(&mut bad),
            Err(RlibReadError::Archive(_))
        ));

        // 2. Truncated archive magic.
        let mut short = Cursor::new(b"!<arc".to_vec());
        assert!(matches!(
            read_rlib_members_from(&mut short),
            Err(RlibReadError::Archive(_))
        ));

        // 3. Truncated 60-byte member header.
        let mut trunc_hdr = AR_MAGIC.to_vec();
        trunc_hdr.extend_from_slice(&[b' '; 30]);
        let mut cursor = Cursor::new(trunc_hdr);
        assert!(matches!(
            read_rlib_members_from(&mut cursor),
            Err(RlibReadError::Archive(_))
        ));

        // 4. Member whose size extends past EOF.
        let mut oob = AR_MAGIC.to_vec();
        let mut hdr = [b' '; AR_HEADER_LEN];
        hdr[..6].copy_from_slice(b"bad.o/");
        hdr[48..52].copy_from_slice(b"9999");
        hdr[58..60].copy_from_slice(AR_HEADER_TRAILER);
        oob.extend_from_slice(&hdr);
        oob.extend_from_slice(b"short");
        let mut cursor = Cursor::new(oob);
        assert!(matches!(
            read_rlib_members_from(&mut cursor),
            Err(RlibReadError::Archive(_))
        ));

        // 5. Corrupt `MIRES\0` member (corrupted S2 / header fails immediately as Object error).
        let mut corrupt_obj = make_mires_object("broken", "x");
        // Flip the format version to trigger ObjectError::Format immediately.
        corrupt_obj[MAGIC.len()] ^= 0xFF;
        let mut archive = AR_MAGIC.to_vec();
        append_ar_member(&mut archive, "broken.o/", &corrupt_obj);
        let mut cursor = Cursor::new(archive);
        match read_rlib_members_from(&mut cursor) {
            Err(RlibReadError::Object { member, error }) => {
                assert_eq!(member, "broken.o");
                assert!(matches!(error, ObjectError::Format { .. }), "{error}");
            }
            other => panic!("expected RlibReadError::Object, got {other:?}"),
        }

        // 6. Corrupt lazy section (S5 sources) succeeds on archive scan and fails closed on access.
        let mut lazy_corrupt = make_mires_object("lazy_bad", "y");
        let parsed = crate::object::read(&lazy_corrupt).unwrap().unwrap();
        let s5 = parsed
            .sections
            .iter()
            .find(|s| s.id == SectionId::Sources as u16)
            .unwrap();
        lazy_corrupt[s5.offset as usize] ^= 0x55;
        let mut archive = AR_MAGIC.to_vec();
        append_ar_member(&mut archive, "lazy_bad.o/", &lazy_corrupt);
        let mut cursor = Cursor::new(archive);
        let members = read_rlib_members_from(&mut cursor).unwrap();
        assert_eq!(members.len(), 1);
        assert!(members[0]
            .object
            .sources()
            .unwrap_err()
            .contains("S5 sources"));

        // 7. Missing filesystem path returns `RlibReadError::Io`.
        let missing = std::env::temp_dir().join("mires-nonexistent-rlib-test-12345.rlib");
        if missing.exists() {
            std::fs::remove_file(&missing).unwrap();
        }
        assert!(matches!(
            read_rlib_members(&missing),
            Err(RlibReadError::Io(err)) if err.kind() == io::ErrorKind::NotFound
        ));
    }

    #[test]
    fn read_rlib_members_reads_from_disk_file() {
        let obj = make_mires_object("disk_crate", "disk_fn");
        let mut archive = AR_MAGIC.to_vec();
        append_ar_member(&mut archive, "lib.rmeta/", &[0xABu8; 4096]);
        append_ar_member(&mut archive, "cgu0.rcgu.o/", &obj);

        let path = std::env::temp_dir().join(format!(
            "mires-rlib-stream-test-{}.rlib",
            std::process::id()
        ));
        std::fs::write(&path, &archive).unwrap();
        let members = read_rlib_members(&path);
        std::fs::remove_file(&path).unwrap();

        let members = members.unwrap();
        assert_eq!(members.len(), 1);
        assert_eq!(members[0].name, "cgu0.rcgu.o");
        assert_eq!(members[0].object.header.crate_name, "disk_crate");
        assert_eq!(members[0].object.items[0].name.as_str(), "disk_fn");
    }
}
