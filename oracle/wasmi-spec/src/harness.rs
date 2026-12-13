#![forbid(unsafe_code)]

use wasm_encoder::{
    CodeSection, ConstExpr, DataSection, ElementSection, Elements, ExportKind, ExportSection,
    Function, FunctionSection, GlobalSection, GlobalType, Instruction, MemArg, MemArgTarget,
    MemorySection, MemoryType, Module as WasmModule, RefType, TableSection, TableType, TypeSection,
    ValType,
};
use wasmi::{
    Config, Engine, Error, Instance, Linker, Module, Store, TrapCode, WasmParams, WasmResults,
};

pub struct SpecLog {
    suite: &'static str,
    assertions: usize,
    digest: u64,
}

impl SpecLog {
    pub fn new(suite: &'static str) -> Self {
        Self {
            suite,
            assertions: 0,
            digest: 0xcbf2_9ce4_8422_2325,
        }
    }

    fn mix_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.digest ^= u64::from(b);
            self.digest = self.digest.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    pub fn record_line(&mut self, label: &str, detail: &str) {
        self.assertions += 1;
        self.mix_bytes(label.as_bytes());
        self.mix_bytes(b"=");
        self.mix_bytes(detail.as_bytes());
        self.mix_bytes(b"\n");
        println!("SPEC|{}|{}={}", self.suite, label, detail);
    }

    pub fn trace(&mut self, tag: &str, detail: &str) {
        self.assertions += 1;
        self.mix_bytes(tag.as_bytes());
        self.mix_bytes(b":");
        self.mix_bytes(detail.as_bytes());
        self.mix_bytes(b"\n");
        println!("TRACE|{}|{}|{}", self.suite, tag, detail);
    }

    pub fn assert_i32(&mut self, label: &str, actual: i32, expected: i32) {
        assert_eq!(
            actual, expected,
            "[{}] {} mismatch: got {actual} (0x{:08x}), expected {expected} (0x{:08x})",
            self.suite, label, actual as u32, expected as u32
        );
        self.record_line(label, &format!("i32:0x{:08x}", actual as u32));
    }

    pub fn assert_i64(&mut self, label: &str, actual: i64, expected: i64) {
        assert_eq!(
            actual, expected,
            "[{}] {} mismatch: got {actual} (0x{:016x}), expected {expected} (0x{:016x})",
            self.suite, label, actual as u64, expected as u64
        );
        self.record_line(label, &format!("i64:0x{:016x}", actual as u64));
    }

    pub fn assert_f32_bits(&mut self, label: &str, actual: f32, expected_bits: u32) {
        let got = actual.to_bits();
        assert_eq!(
            got,
            expected_bits,
            "[{}] {} mismatch: got f32 bits 0x{:08x} ({actual:?}), expected 0x{:08x} ({:?})",
            self.suite,
            label,
            got,
            expected_bits,
            f32::from_bits(expected_bits)
        );
        self.record_line(label, &format!("f32:0x{:08x}", got));
    }

    pub fn assert_f64_bits(&mut self, label: &str, actual: f64, expected_bits: u64) {
        let got = actual.to_bits();
        assert_eq!(
            got,
            expected_bits,
            "[{}] {} mismatch: got f64 bits 0x{:016x} ({actual:?}), expected 0x{:016x} ({:?})",
            self.suite,
            label,
            got,
            expected_bits,
            f64::from_bits(expected_bits)
        );
        self.record_line(label, &format!("f64:0x{:016x}", got));
    }

    /// Official W3C WebAssembly `nan:canonical` / `nan:arithmetic` assertion for `f32`.
    /// Arithmetic NaN results in Wasm have unspecified sign bit and (for arithmetic NaN)
    /// any quiet payload; canonicalizing the logged token ensures bit-exact stdout parity
    /// across native x86_64/aarch64, V8 (Node), and JSC (Bun).
    pub fn assert_f32_nan(&mut self, label: &str, actual: f32, require_canonical: bool) {
        let bits = actual.to_bits();
        assert!(
            actual.is_nan(),
            "[{}] {} expected NaN, got f32 bits 0x{:08x} ({actual:?})",
            self.suite,
            label,
            bits
        );
        let mag = bits & 0x7fff_ffff;
        assert!(
            (mag & 0x0040_0000) != 0,
            "[{}] {} expected quiet NaN, got signaling NaN 0x{:08x}",
            self.suite,
            label,
            bits
        );
        if require_canonical {
            assert_eq!(
                mag, 0x7fc0_0000,
                "[{}] {} expected canonical NaN (0x7fc00000), got 0x{:08x}",
                self.suite, label, bits
            );
            self.record_line(label, "f32:nan:canonical");
        } else {
            self.record_line(label, "f32:nan:arithmetic");
        }
    }

    /// Official W3C WebAssembly `nan:canonical` / `nan:arithmetic` assertion for `f64`.
    pub fn assert_f64_nan(&mut self, label: &str, actual: f64, require_canonical: bool) {
        let bits = actual.to_bits();
        assert!(
            actual.is_nan(),
            "[{}] {} expected NaN, got f64 bits 0x{:016x} ({actual:?})",
            self.suite,
            label,
            bits
        );
        let mag = bits & 0x7fff_ffff_ffff_ffff;
        assert!(
            (mag & 0x0008_0000_0000_0000) != 0,
            "[{}] {} expected quiet NaN, got signaling NaN 0x{:016x}",
            self.suite,
            label,
            bits
        );
        if require_canonical {
            assert_eq!(
                mag, 0x7ff8_0000_0000_0000,
                "[{}] {} expected canonical NaN (0x7ff8000000000000), got 0x{:016x}",
                self.suite, label, bits
            );
            self.record_line(label, "f64:nan:canonical");
        } else {
            self.record_line(label, "f64:nan:arithmetic");
        }
    }

    pub fn assert_trap<T: core::fmt::Debug>(
        &mut self,
        label: &str,
        result: Result<T, Error>,
        expected: TrapCode,
    ) {
        match result {
            Ok(v) => panic!(
                "[{}] {} expected trap {:?}, but succeeded with {:?}",
                self.suite, label, expected, v
            ),
            Err(err) => {
                let got = err.as_trap_code();
                assert_eq!(
                    got,
                    Some(expected),
                    "[{}] {} expected trap {:?}, got error: {err:?}",
                    self.suite,
                    label,
                    expected
                );
                self.record_line(label, &format!("trap:{expected:?}"));
            }
        }
    }

    pub fn assert_bytes_hex(&mut self, label: &str, actual: &[u8], expected: &[u8]) {
        assert_eq!(
            actual,
            expected,
            "[{}] {} byte mismatch (len {} vs {})",
            self.suite,
            label,
            actual.len(),
            expected.len()
        );
        let mut hex = String::with_capacity(actual.len() * 2);
        for &b in actual {
            use core::fmt::Write as _;
            let _ = write!(&mut hex, "{b:02x}");
        }
        self.record_line(label, &format!("bytes:{hex}"));
    }

    pub fn assertions(&self) -> usize {
        self.assertions
    }

    pub fn finish(self) -> usize {
        println!(
            "SUMMARY|{}|assertions={}|digest=0x{:016x}",
            self.suite, self.assertions, self.digest
        );
        self.assertions
    }
}

pub struct WasmRunner {
    pub store: Store<()>,
    pub instance: Instance,
}

impl WasmRunner {
    pub fn instantiate(wasm_bytes: &[u8]) -> Self {
        let mut config = Config::default();
        config.wasm_multi_value(true);
        config.wasm_sign_extension(true);
        config.wasm_saturating_float_to_int(true);
        config.wasm_bulk_memory(true);
        config.wasm_reference_types(true);
        Self::instantiate_with_config(wasm_bytes, config)
    }

    pub fn instantiate_with_config(wasm_bytes: &[u8], config: Config) -> Self {
        let engine = Engine::new(&config);
        let module = Module::new(&engine, wasm_bytes).expect("valid wasm module");
        let mut store = Store::new(&engine, ());
        let linker = <Linker<()>>::new(&engine);
        let instance = linker
            .instantiate_and_start(&mut store, &module)
            .expect("instantiate wasm module");
        Self { store, instance }
    }

    pub fn call<P, R>(&mut self, export: &str, params: P) -> Result<R, Error>
    where
        P: WasmParams,
        R: WasmResults,
    {
        let func = self
            .instance
            .get_typed_func::<P, R>(&self.store, export)
            .unwrap_or_else(|e| panic!("missing exported func `{export}`: {e}"));
        func.call(&mut self.store, params)
    }

    pub fn call_ok<P, R>(&mut self, export: &str, params: P) -> R
    where
        P: WasmParams,
        R: WasmResults,
    {
        self.call(export, params)
            .unwrap_or_else(|e| panic!("unexpected trap in `{export}`: {e}"))
    }

    pub fn read_memory(&self, export: &str, offset: usize, len: usize) -> Vec<u8> {
        let mem = self
            .instance
            .get_memory(&self.store, export)
            .unwrap_or_else(|| panic!("missing exported memory `{export}`"));
        let mut buf = vec![0u8; len];
        mem.read(&self.store, offset, &mut buf)
            .expect("read wasm memory");
        buf
    }

    pub fn write_memory(&mut self, export: &str, offset: usize, bytes: &[u8]) {
        let mem = self
            .instance
            .get_memory(&self.store, export)
            .unwrap_or_else(|| panic!("missing exported memory `{export}`"));
        mem.write(&mut self.store, offset, bytes)
            .expect("write wasm memory");
    }
}

/// Compact builder for pure WebAssembly modules using `wasm-encoder`.
pub struct ModuleBuilder {
    types: Vec<(Vec<ValType>, Vec<ValType>)>,
    funcs: Vec<(u32, Function)>,
    exports: Vec<(String, ExportKind, u32)>,
    memories: Vec<MemoryType>,
    tables: Vec<TableType>,
    globals: Vec<(GlobalType, ConstExpr)>,
    active_elements: Vec<(u32, u32, Vec<u32>)>,
    active_data: Vec<(u32, u32, Vec<u8>)>,
    passive_data: Vec<Vec<u8>>,
}

impl Default for ModuleBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl ModuleBuilder {
    pub fn new() -> Self {
        Self {
            types: Vec::new(),
            funcs: Vec::new(),
            exports: Vec::new(),
            memories: Vec::new(),
            tables: Vec::new(),
            globals: Vec::new(),
            active_elements: Vec::new(),
            active_data: Vec::new(),
            passive_data: Vec::new(),
        }
    }

    pub fn add_type(&mut self, params: &[ValType], results: &[ValType]) -> u32 {
        if let Some(idx) = self
            .types
            .iter()
            .position(|(p, r)| p.as_slice() == params && r.as_slice() == results)
        {
            return idx as u32;
        }
        let idx = self.types.len() as u32;
        self.types.push((params.to_vec(), results.to_vec()));
        idx
    }

    pub fn add_func(
        &mut self,
        export_name: Option<&str>,
        params: &[ValType],
        results: &[ValType],
        locals: &[(u32, ValType)],
        build_body: impl FnOnce(&mut Function),
    ) -> u32 {
        let ty_idx = self.add_type(params, results);
        let func_idx = self.funcs.len() as u32;
        let mut func = Function::new(locals.iter().copied());
        build_body(&mut func);
        func.instruction(&Instruction::End);
        self.funcs.push((ty_idx, func));
        if let Some(name) = export_name {
            self.exports
                .push((name.to_owned(), ExportKind::Func, func_idx));
        }
        func_idx
    }

    pub fn add_unary_op(
        &mut self,
        name: &str,
        in_ty: ValType,
        out_ty: ValType,
        op: Instruction<'_>,
    ) -> u32 {
        self.add_func(Some(name), &[in_ty], &[out_ty], &[], |f| {
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&op);
        })
    }

    pub fn add_binary_op(
        &mut self,
        name: &str,
        in_ty: ValType,
        out_ty: ValType,
        op: Instruction<'_>,
    ) -> u32 {
        self.add_func(Some(name), &[in_ty, in_ty], &[out_ty], &[], |f| {
            f.instruction(&Instruction::LocalGet(0));
            f.instruction(&Instruction::LocalGet(1));
            f.instruction(&op);
        })
    }

    pub fn add_memory(
        &mut self,
        export_name: Option<&str>,
        min_pages: u64,
        max_pages: Option<u64>,
    ) -> u32 {
        let idx = self.memories.len() as u32;
        self.memories.push(MemoryType {
            minimum: min_pages,
            maximum: max_pages,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        if let Some(name) = export_name {
            self.exports
                .push((name.to_owned(), ExportKind::Memory, idx));
        }
        idx
    }

    pub fn add_funcref_table(&mut self, min: u64, max: Option<u64>) -> u32 {
        let idx = self.tables.len() as u32;
        self.tables.push(TableType {
            element_type: RefType::FUNCREF,
            minimum: min,
            maximum: max,
            table64: false,
            shared: false,
        });
        idx
    }

    pub fn add_global(&mut self, val_type: ValType, mutable: bool, init: ConstExpr) -> u32 {
        let idx = self.globals.len() as u32;
        self.globals.push((
            GlobalType {
                val_type,
                mutable,
                shared: false,
            },
            init,
        ));
        idx
    }

    pub fn add_active_elements(&mut self, table_idx: u32, offset: u32, func_indices: Vec<u32>) {
        self.active_elements.push((table_idx, offset, func_indices));
    }

    pub fn add_active_data(&mut self, mem_idx: u32, offset: u32, bytes: Vec<u8>) {
        self.active_data.push((mem_idx, offset, bytes));
    }

    pub fn add_passive_data(&mut self, bytes: Vec<u8>) -> u32 {
        let idx = (self.active_data.len() + self.passive_data.len()) as u32;
        self.passive_data.push(bytes);
        idx
    }

    pub fn finish(&self) -> Vec<u8> {
        let mut module = WasmModule::new();

        if !self.types.is_empty() {
            let mut section = TypeSection::new();
            for (params, results) in &self.types {
                section
                    .ty()
                    .function(params.iter().copied(), results.iter().copied());
            }
            module.section(&section);
        }

        if !self.funcs.is_empty() {
            let mut section = FunctionSection::new();
            for (ty_idx, _) in &self.funcs {
                section.function(*ty_idx);
            }
            module.section(&section);
        }

        if !self.tables.is_empty() {
            let mut section = TableSection::new();
            for table in &self.tables {
                section.table(*table);
            }
            module.section(&section);
        }

        if !self.memories.is_empty() {
            let mut section = MemorySection::new();
            for mem in &self.memories {
                section.memory(*mem);
            }
            module.section(&section);
        }

        if !self.globals.is_empty() {
            let mut section = GlobalSection::new();
            for (ty, init) in &self.globals {
                section.global(*ty, init);
            }
            module.section(&section);
        }

        if !self.exports.is_empty() {
            let mut section = ExportSection::new();
            for (name, kind, idx) in &self.exports {
                section.export(name, *kind, *idx);
            }
            module.section(&section);
        }

        if !self.active_elements.is_empty() {
            let mut section = ElementSection::new();
            for (table_idx, offset, func_indices) in &self.active_elements {
                section.active(
                    Some(*table_idx),
                    &ConstExpr::i32_const(*offset as i32),
                    Elements::Functions(func_indices.as_slice().into()),
                );
            }
            module.section(&section);
        }

        if !self.passive_data.is_empty() {
            let total_data = (self.active_data.len() + self.passive_data.len()) as u32;
            module.section(&wasm_encoder::DataCountSection { count: total_data });
        }

        if !self.funcs.is_empty() {
            let mut section = CodeSection::new();
            for (_, func) in &self.funcs {
                section.function(func);
            }
            module.section(&section);
        }

        if !self.active_data.is_empty() || !self.passive_data.is_empty() {
            let mut section = DataSection::new();
            for (mem_idx, offset, bytes) in &self.active_data {
                section.active(
                    *mem_idx,
                    &ConstExpr::i32_const(*offset as i32),
                    bytes.iter().copied(),
                );
            }
            for bytes in &self.passive_data {
                section.passive(bytes.iter().copied());
            }
            module.section(&section);
        }

        module.finish()
    }
}

pub fn memarg(offset: u64, align_log2: u32) -> MemArg {
    MemArg {
        offset,
        align: align_log2,
        target: MemArgTarget::Memory(0),
        ordering: None,
    }
}
