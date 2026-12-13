#![forbid(unsafe_code)]

use mires_oracle_wasmi_spec::{
    spec_control, spec_float, spec_i32, spec_i64, spec_memory, spec_workloads,
};

#[test]
fn i32_arithmetic_and_traps() {
    let n = spec_i32::run_i32_arithmetic_and_traps();
    assert!(n > 0);
}

#[test]
fn i32_bitwise_shifts_and_counts() {
    let n = spec_i32::run_i32_bitwise_shifts_and_counts();
    assert!(n > 0);
}

#[test]
fn i32_comparisons() {
    let n = spec_i32::run_i32_comparisons();
    assert!(n > 0);
}

#[test]
fn i64_arithmetic_and_traps() {
    let n = spec_i64::run_i64_arithmetic_and_traps();
    assert!(n > 0);
}

#[test]
fn i64_bitwise_shifts_counts_and_extends() {
    let n = spec_i64::run_i64_bitwise_shifts_counts_and_extends();
    assert!(n > 0);
}

#[test]
fn i64_comparisons() {
    let n = spec_i64::run_i64_comparisons();
    assert!(n > 0);
}

#[test]
fn f32_core_spec() {
    let n = spec_float::run_f32_spec();
    assert!(n > 0);
}

#[test]
fn f64_core_spec() {
    let n = spec_float::run_f64_spec();
    assert!(n > 0);
}

#[test]
fn float_conversions_and_reinterpret() {
    let n = spec_float::run_float_conversions_and_reinterpret();
    assert!(n > 0);
}

#[test]
fn control_flow_and_br_table() {
    let n = spec_control::run_control_flow_and_br_table();
    assert!(n > 0);
}

#[test]
fn recursion_call_indirect_and_multivalue() {
    let n = spec_control::run_recursion_call_indirect_and_multivalue();
    assert!(n > 0);
}

#[test]
fn memory_grow_fill_copy_and_init() {
    let n = spec_memory::run_memory_grow_fill_copy_and_init();
    assert!(n > 0);
}

#[test]
fn memory_unaligned_subwidth_and_oob() {
    let n = spec_memory::run_memory_unaligned_subwidth_and_oob();
    assert!(n > 0);
}

#[test]
fn workload_fibonacci() {
    let n = spec_workloads::run_workload_fibonacci();
    assert!(n > 0);
}

#[test]
fn workload_sha256() {
    let n = spec_workloads::run_workload_sha256();
    assert!(n > 0);
}

#[test]
fn workload_crc32() {
    let n = spec_workloads::run_workload_crc32();
    assert!(n > 0);
}

#[test]
fn workload_quicksort() {
    let n = spec_workloads::run_workload_quicksort();
    assert!(n > 0);
}
