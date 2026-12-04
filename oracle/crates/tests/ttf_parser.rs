use ttf_parser::{Face, GlyphId, OutlineBuilder};

fn build_minimal_ttf() -> Vec<u8> {
    // Minimal valid TrueType binary with tables: cmap, glyf, head, hhea, hmtx, loca, maxp.
    fn pad4(v: &mut Vec<u8>) {
        while v.len() % 4 != 0 {
            v.push(0);
        }
    }

    // head (54 bytes): unitsPerEm=1000, indexToLocFormat=0 (short offsets)
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // majorVersion=1, minor=0
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    head[36..38].copy_from_slice(&0i16.to_be_bytes()); // xMin
    head[38..40].copy_from_slice(&0i16.to_be_bytes()); // yMin
    head[40..42].copy_from_slice(&600i16.to_be_bytes()); // xMax
    head[42..44].copy_from_slice(&700i16.to_be_bytes()); // yMax
    head[50..52].copy_from_slice(&0i16.to_be_bytes()); // indexToLocFormat = 0 (short)

    // hhea (36 bytes): ascender=800, descender=-200, numberOfHMetrics=2
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    hhea[4..6].copy_from_slice(&800i16.to_be_bytes());
    hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes());
    hhea[34..36].copy_from_slice(&2u16.to_be_bytes()); // numberOfHMetrics = 2

    // maxp (6 bytes v0.5 or 32 bytes v1.0): numGlyphs = 2 (.notdef=0, 'A'=1)
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&2u16.to_be_bytes()); // numGlyphs = 2

    // hmtx (8 bytes: 2 glyphs * (u16 advanceWidth + i16 lsb))
    let mut hmtx = Vec::new();
    hmtx.extend_from_slice(&500u16.to_be_bytes());
    hmtx.extend_from_slice(&0i16.to_be_bytes());
    hmtx.extend_from_slice(&650u16.to_be_bytes());
    hmtx.extend_from_slice(&25i16.to_be_bytes());

    // glyf: glyph 0 empty, glyph 1 simple triangle (0,0) -> (600,0) -> (300,700)
    let mut glyf = Vec::new();
    glyf.extend_from_slice(&1i16.to_be_bytes()); // numberOfContours = 1
    glyf.extend_from_slice(&0i16.to_be_bytes()); // xMin
    glyf.extend_from_slice(&0i16.to_be_bytes()); // yMin
    glyf.extend_from_slice(&600i16.to_be_bytes()); // xMax
    glyf.extend_from_slice(&700i16.to_be_bytes()); // yMax
    glyf.extend_from_slice(&2u16.to_be_bytes()); // endPtsOfContours[0] = 2 (3 points)
    glyf.extend_from_slice(&0u16.to_be_bytes()); // instructionLength = 0
                                                 // flags: 3 points all on-curve (bit 0 = 1), 16-bit deltas (no short flags)
    glyf.extend_from_slice(&[1u8, 1u8, 1u8]);
    // x deltas: 0, +600, -300
    glyf.extend_from_slice(&0i16.to_be_bytes());
    glyf.extend_from_slice(&600i16.to_be_bytes());
    glyf.extend_from_slice(&(-300i16).to_be_bytes());
    // y deltas: 0, 0, +700
    glyf.extend_from_slice(&0i16.to_be_bytes());
    glyf.extend_from_slice(&0i16.to_be_bytes());
    glyf.extend_from_slice(&700i16.to_be_bytes());
    if glyf.len() % 2 != 0 {
        glyf.push(0);
    }

    // loca (short format: offsets / 2 for glyph 0, glyph 1, end)
    let mut loca = Vec::new();
    loca.extend_from_slice(&0u16.to_be_bytes()); // glyph 0 start = 0
    loca.extend_from_slice(&0u16.to_be_bytes()); // glyph 1 start = 0 (glyph 0 empty)
    loca.extend_from_slice(&((glyf.len() / 2) as u16).to_be_bytes()); // end

    // cmap: format 4 subtable mapping 'A' (0x41) -> glyph 1
    let mut sub4 = Vec::new();
    sub4.extend_from_slice(&4u16.to_be_bytes()); // format = 4
    sub4.extend_from_slice(&32u16.to_be_bytes()); // length = 32
    sub4.extend_from_slice(&0u16.to_be_bytes()); // language
    sub4.extend_from_slice(&4u16.to_be_bytes()); // segCountX2 = 4 (2 segments: 'A' and 0xFFFF)
    sub4.extend_from_slice(&4u16.to_be_bytes()); // searchRange
    sub4.extend_from_slice(&1u16.to_be_bytes()); // entrySelector
    sub4.extend_from_slice(&0u16.to_be_bytes()); // rangeShift
                                                 // endCode: 0x0041, 0xFFFF
    sub4.extend_from_slice(&0x0041u16.to_be_bytes());
    sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    sub4.extend_from_slice(&0u16.to_be_bytes()); // reservedPad
                                                 // startCode: 0x0041, 0xFFFF
    sub4.extend_from_slice(&0x0041u16.to_be_bytes());
    sub4.extend_from_slice(&0xFFFFu16.to_be_bytes());
    // idDelta: (1 - 0x41) = -64, 1
    sub4.extend_from_slice(&(-64i16).to_be_bytes());
    sub4.extend_from_slice(&1i16.to_be_bytes());
    // idRangeOffset: 0, 0
    sub4.extend_from_slice(&0u16.to_be_bytes());
    sub4.extend_from_slice(&0u16.to_be_bytes());
    assert_eq!(sub4.len(), 32);

    let mut cmap = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes()); // version
    cmap.extend_from_slice(&1u16.to_be_bytes()); // numTables = 1
    cmap.extend_from_slice(&3u16.to_be_bytes()); // platformID = Windows
    cmap.extend_from_slice(&1u16.to_be_bytes()); // encodingID = Unicode BMP
    cmap.extend_from_slice(&12u32.to_be_bytes()); // offset = 12
    cmap.extend_from_slice(&sub4);

    let tables: [(&[u8; 4], Vec<u8>); 7] = [
        (b"cmap", cmap),
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];

    let num_tables = tables.len() as u16;
    let mut font = Vec::new();
    font.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // sfntVersion
    font.extend_from_slice(&num_tables.to_be_bytes());
    font.extend_from_slice(&64u16.to_be_bytes()); // searchRange
    font.extend_from_slice(&2u16.to_be_bytes()); // entrySelector
    font.extend_from_slice(&48u16.to_be_bytes()); // rangeShift

    let mut offset = 12 + tables.len() * 16;
    let mut body = Vec::new();
    for (tag, mut data) in tables {
        let len = data.len() as u32;
        pad4(&mut data);
        font.extend_from_slice(tag);
        font.extend_from_slice(&0u32.to_be_bytes()); // checksum (ignored by ttf-parser)
        font.extend_from_slice(&(offset as u32).to_be_bytes());
        font.extend_from_slice(&len.to_be_bytes());
        offset += data.len();
        body.extend_from_slice(&data);
    }
    font.extend_from_slice(&body);
    font
}

#[derive(Default)]
struct Counter {
    moves: usize,
    lines: usize,
    closes: usize,
}

impl OutlineBuilder for Counter {
    fn move_to(&mut self, _x: f32, _y: f32) {
        self.moves += 1;
    }
    fn line_to(&mut self, _x: f32, _y: f32) {
        self.lines += 1;
    }
    fn quad_to(&mut self, _x1: f32, _y1: f32, _x: f32, _y: f32) {}
    fn curve_to(&mut self, _x1: f32, _y1: f32, _x2: f32, _y2: f32, _x: f32, _y: f32) {}
    fn close(&mut self) {
        self.closes += 1;
    }
}

#[test]
fn parse_ttf_metrics_cmap_and_glyph_outline() {
    let bytes = build_minimal_ttf();
    let face = Face::parse(&bytes, 0).expect("valid minimal TTF");
    assert_eq!(face.units_per_em(), 1000);
    assert_eq!(face.ascender(), 800);
    assert_eq!(face.descender(), -200);
    assert_eq!(face.number_of_glyphs(), 2);

    let gid = face.glyph_index('A').expect("cmap lookup for 'A'");
    assert_eq!(gid, GlyphId(1));
    assert_eq!(face.glyph_index('B'), None);
    assert_eq!(face.glyph_hor_advance(gid), Some(650));
    assert_eq!(face.glyph_hor_side_bearing(gid), Some(25));

    let mut counter = Counter::default();
    let bbox = face
        .outline_glyph(gid, &mut counter)
        .expect("triangle outline");
    assert_eq!(bbox.x_min, 0);
    assert_eq!(bbox.y_min, 0);
    assert_eq!(bbox.x_max, 600);
    assert_eq!(bbox.y_max, 700);
    assert_eq!(counter.moves, 1);
    assert_eq!(counter.lines, 3);
    assert_eq!(counter.closes, 1);

    assert!(Face::parse(b"not a font", 0).is_err());
}
