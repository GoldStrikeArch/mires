#![forbid(unsafe_code)]

//! `Path`, `PathBuf`, `Components`, `OsStr`, `LocalKey`, `thread`, `Instant`,
//! `SystemTime`, `io::{Read,Write,BufRead}` forwarding, and Unicode `str`/`char`
//! Case-Folding & UTF-8 Torture Suite.

use std::cell::{Cell, RefCell};
use std::ffi::OsStr;
use std::hint::black_box;
use std::io::{self, BufRead, Read, Write};
use std::panic::{self, AssertUnwindSafe};
use std::path::{Component, Path, PathBuf};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[test]
fn path_components_as_path_and_double_ended_iteration() {
    // 1) "/a/b"
    let mut comps = Path::new("/a/b").components();
    assert_eq!(comps.as_path(), Path::new("/a/b"));
    assert_eq!(comps.next(), Some(Component::RootDir));
    assert_eq!(comps.as_path(), Path::new("a/b"));
    assert_eq!(comps.next(), Some(Component::Normal(OsStr::new("a"))));
    assert_eq!(comps.as_path(), Path::new("b"));
    assert_eq!(comps.next(), Some(Component::Normal(OsStr::new("b"))));
    assert_eq!(comps.as_path(), Path::new(""));
    assert_eq!(comps.next(), None);

    // Reverse iteration on "/a/b"
    let mut rev = Path::new("/a/b").components();
    assert_eq!(rev.next_back(), Some(Component::Normal(OsStr::new("b"))));
    assert_eq!(rev.as_path(), Path::new("/a"));
    assert_eq!(rev.next_back(), Some(Component::Normal(OsStr::new("a"))));
    assert_eq!(rev.as_path(), Path::new("/"));
    assert_eq!(rev.next_back(), Some(Component::RootDir));
    assert_eq!(rev.as_path(), Path::new(""));
    assert_eq!(rev.next_back(), None);

    // 2) "./a/b"
    let mut dot_rel = Path::new("./a/b").components();
    assert_eq!(dot_rel.as_path(), Path::new("./a/b"));
    assert_eq!(dot_rel.next(), Some(Component::CurDir));
    assert_eq!(dot_rel.as_path(), Path::new("a/b"));
    assert_eq!(dot_rel.next(), Some(Component::Normal(OsStr::new("a"))));
    assert_eq!(dot_rel.as_path(), Path::new("b"));
    assert_eq!(dot_rel.next(), Some(Component::Normal(OsStr::new("b"))));
    assert_eq!(dot_rel.as_path(), Path::new(""));
    assert_eq!(dot_rel.next(), None);

    // 3) "."
    let mut dot = Path::new(".").components();
    assert_eq!(dot.as_path(), Path::new("."));
    assert_eq!(dot.next(), Some(Component::CurDir));
    assert_eq!(dot.as_path(), Path::new(""));
    assert_eq!(dot.next(), None);
}

#[test]
fn path_strip_prefix_double_slash_roundtrip_parent_ancestors_extension_join_osstr() {
    // 1) `strip_prefix` on repeated slashes MUST produce a relative path that round-trips cleanly!
    let s1 = Path::new("a//b").strip_prefix("a").unwrap();
    assert!(
        !s1.is_absolute(),
        "strip_prefix(\"a\") on \"a//b\" must be relative, got {s1:?}"
    );
    assert_eq!(s1, Path::new("b"));
    assert_eq!(Path::new("a").join(s1), Path::new("a/b"));

    let s2 = Path::new("/a//b").strip_prefix("/a").unwrap();
    assert!(
        !s2.is_absolute(),
        "strip_prefix(\"/a\") on \"/a//b\" must be relative, got {s2:?}"
    );
    assert_eq!(s2, Path::new("b"));
    assert_eq!(Path::new("/a").join(s2), Path::new("/a/b"));

    let s3 = Path::new("/a///b/c").strip_prefix("/a/").unwrap();
    assert!(!s3.is_absolute());
    assert_eq!(s3, Path::new("b/c"));
    assert_eq!(Path::new("/a/").join(s3), Path::new("/a/b/c"));

    assert_eq!(Path::new("a/b").strip_prefix("a/b").unwrap(), Path::new(""));
    assert!(Path::new("/a/b").strip_prefix("a").is_err());

    // 2) `parent()` & `ancestors()` on trailing `/.` paths
    assert_eq!(Path::new("/a/b/.").parent(), Some(Path::new("/a")));
    assert_eq!(
        Path::new("/a/b/.").ancestors().collect::<Vec<_>>(),
        vec![Path::new("/a/b/."), Path::new("/a"), Path::new("/")]
    );

    assert_eq!(Path::new("/.").parent(), None);
    assert_eq!(
        Path::new("/.").ancestors().collect::<Vec<_>>(),
        vec![Path::new("/.")]
    );

    assert_eq!(Path::new("a/.").parent(), Some(Path::new("")));
    assert_eq!(
        Path::new("a/.").ancestors().collect::<Vec<_>>(),
        vec![Path::new("a/."), Path::new("")]
    );

    assert_eq!(Path::new("/").parent(), None);
    assert_eq!(Path::new("").parent(), None);

    // 3) `set_extension` on "/a/b/." trims trailing "/." and sets extension on "b" -> "/a/b.txt";
    //    whereas "/." and "." have no normal file_name and return false!
    let mut dot_path = PathBuf::from("/a/b/.");
    assert!(dot_path.set_extension("txt"));
    assert_eq!(dot_path, Path::new("/a/b.txt"));

    let mut root_dot = PathBuf::from("/.");
    assert!(!root_dot.set_extension("txt"));
    assert_eq!(root_dot, Path::new("/."));

    let mut cur_dot = PathBuf::from(".");
    assert!(!cur_dot.set_extension("txt"));
    assert_eq!(cur_dot, Path::new("."));

    let mut file_path = PathBuf::from("/a/b/file.rs");
    assert!(file_path.set_extension("mjs"));
    assert_eq!(file_path, Path::new("/a/b/file.mjs"));
    assert!(file_path.set_extension(""));
    assert_eq!(file_path, Path::new("/a/b/file"));

    // `set_extension` MUST panic when extension contains '/'
    let slash_ext = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut p = PathBuf::from("foo.txt");
        let _ = p.set_extension("a/b");
    }));
    assert!(
        slash_ext.is_err(),
        "PathBuf::set_extension with '/' separator MUST panic"
    );

    // 4) `Path::new("a").join("") == Path::new("a/")` (preserving trailing slash!)
    let joined = Path::new("a").join("");
    assert_eq!(joined, Path::new("a/"));
    assert_eq!(joined.to_str(), Some("a/"));
    assert_eq!(Path::new("").join("a"), Path::new("a"));
    assert_eq!(Path::new("a").join("/b"), Path::new("/b"));

    // 5) `<&OsStr>::default()`
    let default_os: &OsStr = Default::default();
    assert!(default_os.is_empty());
    assert_eq!(default_os.len(), 0);
    assert_eq!(default_os.to_str(), Some(""));
    assert_eq!(default_os, OsStr::new(""));
}

#[test]
fn local_key_cell_and_refcell_set_does_not_run_lazy_initializer() {
    static CELL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static REFCELL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
    static READ_FIRST_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);

    thread_local! {
        static LAZY_CELL: Cell<u32> = {
            CELL_INIT_CALLS.fetch_add(1, Ordering::SeqCst);
            Cell::new(999)
        };
        static LAZY_REFCELL: RefCell<String> = {
            REFCELL_INIT_CALLS.fetch_add(1, Ordering::SeqCst);
            RefCell::new(String::from("should-never-run"))
        };
        static READ_FIRST_CELL: Cell<u32> = {
            READ_FIRST_INIT_CALLS.fetch_add(1, Ordering::SeqCst);
            Cell::new(77)
        };
    }

    // Calling `.set()` first on LocalKey<Cell<T>> MUST skip the lazy initializer!
    LAZY_CELL.set(42);
    assert_eq!(
        CELL_INIT_CALLS.load(Ordering::SeqCst),
        0,
        "LocalKey<Cell>::set() MUST NOT run lazy initializer"
    );
    assert_eq!(LAZY_CELL.get(), 42);
    LAZY_CELL.set(100);
    assert_eq!(LAZY_CELL.get(), 100);
    assert_eq!(LAZY_CELL.replace(200), 100);
    assert_eq!(LAZY_CELL.take(), 200);
    assert_eq!(LAZY_CELL.get(), 0);
    assert_eq!(CELL_INIT_CALLS.load(Ordering::SeqCst), 0);

    // Calling `.set()` first on LocalKey<RefCell<T>> MUST skip the lazy initializer!
    LAZY_REFCELL.set(String::from("overridden-first"));
    assert_eq!(
        REFCELL_INIT_CALLS.load(Ordering::SeqCst),
        0,
        "LocalKey<RefCell>::set() MUST NOT run lazy initializer"
    );
    assert_eq!(LAZY_REFCELL.with_borrow(|s| s.clone()), "overridden-first");
    LAZY_REFCELL.with_borrow_mut(|s| s.push_str("+mut"));
    assert_eq!(
        LAZY_REFCELL.replace(String::from("replaced")),
        "overridden-first+mut"
    );
    assert_eq!(LAZY_REFCELL.take(), "replaced");
    assert_eq!(LAZY_REFCELL.with_borrow(|s| s.len()), 0);
    assert_eq!(REFCELL_INIT_CALLS.load(Ordering::SeqCst), 0);

    // Control: calling `.get()` first DOES run the lazy initializer exactly once.
    assert_eq!(READ_FIRST_CELL.get(), 77);
    assert_eq!(READ_FIRST_INIT_CALLS.load(Ordering::SeqCst), 1);
    READ_FIRST_CELL.set(88);
    assert_eq!(READ_FIRST_CELL.get(), 88);
    assert_eq!(READ_FIRST_INIT_CALLS.load(Ordering::SeqCst), 1);
}

#[test]
fn thread_sleep_zero_yield_and_park_token() {
    std::thread::sleep(Duration::ZERO);
    std::thread::yield_now();
    std::thread::current().unpark();
    std::thread::park();
    std::thread::park_timeout(Duration::ZERO);
    assert!(std::thread::available_parallelism().unwrap().get() >= 1);
}

#[test]
fn instant_monotonicity_and_system_time_boundary_arithmetic() {
    // 1) Monotonicity across tight loop of 4,000 Instant::now() calls
    let start = Instant::now();
    let mut prev = start;
    let mut observed_advance = false;
    for _ in 0..4_000 {
        let curr = Instant::now();
        assert!(
            curr >= prev,
            "Instant::now() moved backwards: prev={prev:?}, curr={curr:?}"
        );
        let d = curr
            .checked_duration_since(prev)
            .expect("monotonic Instant::checked_duration_since must be Some");
        assert_eq!(d, curr.saturating_duration_since(prev));
        assert_eq!(d, curr.duration_since(prev));
        if curr > prev {
            observed_advance = true;
            assert_eq!(prev.checked_duration_since(curr), None);
            assert_eq!(prev.saturating_duration_since(curr), Duration::ZERO);
        }
        prev = curr;
    }
    let _ = black_box(observed_advance);
    assert!(prev.checked_duration_since(start).is_some());

    // Instant arithmetic with Duration::ZERO and nanosecond step
    let plus_1ns = start.checked_add(Duration::from_nanos(1)).unwrap();
    assert_eq!(plus_1ns.duration_since(start), Duration::from_nanos(1));
    assert_eq!(start.checked_add(Duration::ZERO), Some(start));
    assert_eq!(start.checked_sub(Duration::ZERO), Some(start));

    // 2) SystemTime::duration_since boundary arithmetic (carry/borrow + pre-epoch crossing)
    assert_eq!(
        UNIX_EPOCH.duration_since(UNIX_EPOCH).unwrap(),
        Duration::ZERO
    );

    let t1 = UNIX_EPOCH + Duration::new(100, 750_000_000);
    let t2 = UNIX_EPOCH + Duration::new(101, 250_000_000);
    assert_eq!(
        t2.duration_since(t1).unwrap(),
        Duration::new(0, 500_000_000)
    );
    assert_eq!(
        t1.duration_since(t2).unwrap_err().duration(),
        Duration::new(0, 500_000_000)
    );

    // Pre-epoch to post-epoch crossing with nanosecond borrow/carry
    let pre = UNIX_EPOCH
        .checked_sub(Duration::new(2, 600_000_000))
        .unwrap();
    let post = UNIX_EPOCH
        .checked_add(Duration::new(3, 700_000_000))
        .unwrap();
    assert_eq!(
        post.duration_since(pre).unwrap(),
        Duration::new(6, 300_000_000)
    );
    assert_eq!(
        pre.duration_since(post).unwrap_err().duration(),
        Duration::new(6, 300_000_000)
    );
    assert_eq!(
        UNIX_EPOCH.duration_since(pre).unwrap(),
        Duration::new(2, 600_000_000)
    );
    assert_eq!(
        pre.duration_since(UNIX_EPOCH).unwrap_err().duration(),
        Duration::new(2, 600_000_000)
    );

    // Sanity check real SystemTime::now() is well after 2020-01-01
    let now = SystemTime::now();
    let since_epoch = now.duration_since(UNIX_EPOCH).unwrap();
    assert!(since_epoch.as_secs() > 1_577_836_800);
}

#[test]
fn io_read_write_bufread_forwarding_through_box_dyn_and_mut_ref() {
    #[derive(Default, Debug, Clone, PartialEq, Eq)]
    struct IoCounts {
        read_calls: usize,
        read_exact_calls: usize,
        read_to_end_calls: usize,
        read_to_string_calls: usize,
        read_until_calls: usize,
        read_line_calls: usize,
        write_calls: usize,
        write_all_calls: usize,
        write_fmt_calls: usize,
        flush_calls: usize,
    }

    struct TrackedReader {
        data: Vec<u8>,
        pos: usize,
        counts: Rc<RefCell<IoCounts>>,
    }

    impl TrackedReader {
        fn new(bytes: &[u8], counts: Rc<RefCell<IoCounts>>) -> Self {
            Self {
                data: bytes.to_vec(),
                pos: 0,
                counts,
            }
        }
    }

    impl Read for TrackedReader {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.counts.borrow_mut().read_calls += 1;
            let avail = self.data.len().saturating_sub(self.pos);
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }

        fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
            self.counts.borrow_mut().read_exact_calls += 1;
            let avail = self.data.len().saturating_sub(self.pos);
            if avail < buf.len() {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short"));
            }
            buf.copy_from_slice(&self.data[self.pos..self.pos + buf.len()]);
            self.pos += buf.len();
            Ok(())
        }

        fn read_to_end(&mut self, buf: &mut Vec<u8>) -> io::Result<usize> {
            self.counts.borrow_mut().read_to_end_calls += 1;
            let rem = &self.data[self.pos..];
            buf.extend_from_slice(rem);
            let n = rem.len();
            self.pos = self.data.len();
            Ok(n)
        }

        fn read_to_string(&mut self, buf: &mut String) -> io::Result<usize> {
            self.counts.borrow_mut().read_to_string_calls += 1;
            let rem = core::str::from_utf8(&self.data[self.pos..])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "utf8"))?;
            buf.push_str(rem);
            let n = rem.len();
            self.pos = self.data.len();
            Ok(n)
        }
    }

    impl BufRead for TrackedReader {
        fn fill_buf(&mut self) -> io::Result<&[u8]> {
            Ok(&self.data[self.pos..])
        }

        fn consume(&mut self, amt: usize) {
            self.pos = (self.pos + amt).min(self.data.len());
        }

        fn read_until(&mut self, byte: u8, buf: &mut Vec<u8>) -> io::Result<usize> {
            self.counts.borrow_mut().read_until_calls += 1;
            let rem = &self.data[self.pos..];
            let take = match rem.iter().position(|&b| b == byte) {
                Some(idx) => idx + 1,
                None => rem.len(),
            };
            buf.extend_from_slice(&rem[..take]);
            self.pos += take;
            Ok(take)
        }

        fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
            self.counts.borrow_mut().read_line_calls += 1;
            let rem = &self.data[self.pos..];
            let take = match rem.iter().position(|&b| b == b'\n') {
                Some(idx) => idx + 1,
                None => rem.len(),
            };
            let s = core::str::from_utf8(&rem[..take])
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "utf8"))?;
            buf.push_str(s);
            self.pos += take;
            Ok(take)
        }
    }

    struct TrackedWriter {
        out: Rc<RefCell<Vec<u8>>>,
        counts: Rc<RefCell<IoCounts>>,
    }

    impl Write for TrackedWriter {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.counts.borrow_mut().write_calls += 1;
            self.out.borrow_mut().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.counts.borrow_mut().flush_calls += 1;
            Ok(())
        }

        fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
            self.counts.borrow_mut().write_all_calls += 1;
            self.out.borrow_mut().extend_from_slice(buf);
            Ok(())
        }

        fn write_fmt(&mut self, fmt: core::fmt::Arguments<'_>) -> io::Result<()> {
            self.counts.borrow_mut().write_fmt_calls += 1;
            let s = std::fmt::format(fmt);
            self.out.borrow_mut().extend_from_slice(s.as_bytes());
            Ok(())
        }
    }

    fn drive_read<R: Read>(mut r: R) -> ([u8; 4], Vec<u8>) {
        let mut head = [0u8; 4];
        r.read_exact(&mut head).unwrap();
        let mut rest = Vec::new();
        r.read_to_end(&mut rest).unwrap();
        (head, rest)
    }

    fn drive_read_str<R: Read>(mut r: R) -> String {
        let mut s = String::new();
        r.read_to_string(&mut s).unwrap();
        s
    }

    fn drive_bufread<R: BufRead>(mut r: R) -> (Vec<u8>, String) {
        let mut until = Vec::new();
        r.read_until(b':', &mut until).unwrap();
        let mut line = String::new();
        r.read_line(&mut line).unwrap();
        (until, line)
    }

    fn drive_write<W: Write>(mut w: W) {
        w.write_all(b"abc:").unwrap();
        write!(w, "{}", 42).unwrap();
        w.flush().unwrap();
    }

    // 1) Forwarding through `&mut T`, `Box<T>`, `Box<dyn Read>`, `&mut dyn Read`
    let counts = Rc::new(RefCell::new(IoCounts::default()));
    {
        let mut r1 = TrackedReader::new(b"HEADtail", counts.clone());
        assert_eq!(drive_read(&mut r1), (*b"HEAD", b"tail".to_vec()));

        let r2: Box<TrackedReader> = Box::new(TrackedReader::new(b"1234rest", counts.clone()));
        assert_eq!(drive_read(r2), (*b"1234", b"rest".to_vec()));

        let r3: Box<dyn Read> = Box::new(TrackedReader::new(b"ABCDxyz", counts.clone()));
        assert_eq!(drive_read(r3), (*b"ABCD", b"xyz".to_vec()));

        let mut r4_raw = TrackedReader::new(b"hello-str", counts.clone());
        let r4: &mut dyn Read = &mut r4_raw;
        assert_eq!(drive_read_str(r4), "hello-str");
    }
    {
        let c = counts.borrow();
        assert_eq!(
            c.read_exact_calls, 3,
            "read_exact must forward through &mut T, Box<T>, Box<dyn Read>"
        );
        assert_eq!(
            c.read_to_end_calls, 3,
            "read_to_end must forward through &mut T, Box<T>, Box<dyn Read>"
        );
        assert_eq!(
            c.read_to_string_calls, 1,
            "read_to_string must forward through &mut dyn Read"
        );
        assert_eq!(
            c.read_calls, 0,
            "default Read fallback must NOT have been used"
        );
    }

    // 2) Forwarding through `&mut T`, `Box<dyn BufRead>`, `&mut dyn BufRead`
    {
        let mut b1 = TrackedReader::new(b"key:line1\n", counts.clone());
        assert_eq!(
            drive_bufread(&mut b1),
            (b"key:".to_vec(), String::from("line1\n"))
        );

        let b2: Box<dyn BufRead> = Box::new(TrackedReader::new(b"k2:line2\n", counts.clone()));
        assert_eq!(
            drive_bufread(b2),
            (b"k2:".to_vec(), String::from("line2\n"))
        );

        let mut b3_raw = TrackedReader::new(b"k3:line3\n", counts.clone());
        let b3: &mut dyn BufRead = &mut b3_raw;
        assert_eq!(
            drive_bufread(b3),
            (b"k3:".to_vec(), String::from("line3\n"))
        );
    }
    {
        let c = counts.borrow();
        assert_eq!(
            c.read_until_calls, 3,
            "read_until must forward through &mut T, Box<dyn BufRead>, &mut dyn BufRead"
        );
        assert_eq!(
            c.read_line_calls, 3,
            "read_line must forward through &mut T, Box<dyn BufRead>, &mut dyn BufRead"
        );
    }

    // 3) Forwarding through `&mut T`, `Box<T>`, `Box<dyn Write>`, `&mut dyn Write`
    let out = Rc::new(RefCell::new(Vec::new()));
    {
        let mut w1 = TrackedWriter {
            out: out.clone(),
            counts: counts.clone(),
        };
        drive_write(&mut w1);

        let w2: Box<TrackedWriter> = Box::new(TrackedWriter {
            out: out.clone(),
            counts: counts.clone(),
        });
        drive_write(w2);

        let w3: Box<dyn Write> = Box::new(TrackedWriter {
            out: out.clone(),
            counts: counts.clone(),
        });
        drive_write(w3);

        let mut w4_raw = TrackedWriter {
            out: out.clone(),
            counts: counts.clone(),
        };
        let w4: &mut dyn Write = &mut w4_raw;
        drive_write(w4);
    }
    {
        let c = counts.borrow();
        assert_eq!(
            c.write_all_calls, 4,
            "write_all must forward through &mut T, Box<T>, Box<dyn Write>, &mut dyn Write"
        );
        assert_eq!(
            c.write_fmt_calls, 4,
            "write_fmt must forward through &mut T, Box<T>, Box<dyn Write>, &mut dyn Write"
        );
        assert_eq!(c.flush_calls, 4);
        assert_eq!(
            c.write_calls, 0,
            "default Write fallback must NOT have been used"
        );
    }
    assert_eq!(*out.borrow(), b"abc:42abc:42abc:42abc:42");
}

#[test]
fn unicode_str_vs_char_case_folding_astral_slicing_and_char_indices() {
    // 1) German sharp s ('ß' -> "SS" on uppercase, multi-char expansion)
    assert_eq!(black_box('ß').to_uppercase().collect::<String>(), "SS");
    assert_eq!(black_box("ß").to_uppercase(), "SS");
    assert_eq!(black_box("straße").to_uppercase(), "STRASSE");
    assert_eq!(black_box("STRASSE").to_lowercase(), "strasse");

    // 2) Turkish dotted capital I ('İ' U+0130 -> "i\u{0307}" on lowercase)
    assert_eq!(
        black_box('\u{0130}').to_lowercase().collect::<String>(),
        "i\u{0307}"
    );
    assert_eq!(black_box("\u{0130}").to_lowercase(), "i\u{0307}");
    assert_eq!(black_box("\u{0130}").to_lowercase().len(), 3); // 'i' (1) + U+0307 (2)

    // 3) Greek final sigma ('Σ' -> 'ς' at end of word in str::to_lowercase, ALWAYS 'σ' in char::to_lowercase!)
    assert_eq!(black_box('Σ').to_lowercase().collect::<String>(), "σ");
    assert_eq!(black_box("Σ").to_lowercase(), "σ");
    assert_eq!(black_box("ΟΔΥΣΣΕΥΣ").to_lowercase(), "οδυσσευς");
    assert_eq!(black_box("ΟΔΥΣΣΕΥΣ!").to_lowercase(), "οδυσσευς!");
    assert_eq!(black_box("ΣΑ").to_lowercase(), "σα");
    assert_eq!(black_box("ΑΣ").to_lowercase(), "ας");
    assert_eq!(black_box("ΑΣΑ").to_lowercase(), "ασα");

    // 4) Astral-plane characters (UTF-16 surrogate pairs in JS!) including Deseret case folding
    let astral = black_box("🦀🚀\u{10400}\u{10428}😀");
    assert_eq!(astral.len(), 20); // 5 chars * 4 UTF-8 bytes
    assert_eq!(astral.chars().count(), 5);
    assert_eq!(
        astral.char_indices().collect::<Vec<_>>(),
        vec![
            (0, '🦀'),
            (4, '🚀'),
            (8, '\u{10400}'),
            (12, '\u{10428}'),
            (16, '😀'),
        ]
    );
    assert_eq!("\u{10400}".to_lowercase(), "\u{10428}");
    assert_eq!("\u{10428}".to_uppercase(), "\u{10400}");
    assert_eq!('\u{10400}'.to_lowercase().collect::<String>(), "\u{10428}");
    assert_eq!('\u{10428}'.to_uppercase().collect::<String>(), "\u{10400}");

    // Multi-byte slicing, char boundaries, search, rsplit_once across BMP + astral + combining marks
    assert_eq!(&astral[4..12], "🚀\u{10400}");
    assert!(astral.is_char_boundary(0));
    assert!(!astral.is_char_boundary(1));
    assert!(!astral.is_char_boundary(2));
    assert!(!astral.is_char_boundary(3));
    assert!(astral.is_char_boundary(4));
    assert_eq!(astral.floor_char_boundary(6), 4);
    assert_eq!(astral.ceil_char_boundary(6), 8);

    // 'a'(1) + '·'(2) + 'é'(2) + '·'(2) = 7; '🦀'(4) -> 11; '·'(2) -> 13
    let mixed = black_box("a·é·🦀·é·z");
    assert_eq!(mixed.find('🦀'), Some(7));
    assert_eq!(mixed.rfind('é'), Some(13));
    assert_eq!(mixed.rsplit_once('·'), Some(("a·é·🦀·é", "z")));
    assert_eq!(mixed.split_at(7), ("a·é·", "🦀·é·z"));
    assert_eq!(mixed.replace('🦀', "Σ"), "a·é·Σ·é·z");
}
