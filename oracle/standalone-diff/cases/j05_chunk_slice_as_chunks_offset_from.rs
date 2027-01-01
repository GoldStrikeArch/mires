// Regression N05: `__rt.offset_from` must unwrap `_chunk_view_of` so `slice::as_chunks`
// pointers report exact element and byte distances across subslices.

use std::hint::black_box;

pub fn show() {
    let arr = black_box([10u32, 20, 30, 40, 50, 60, 70, 80]);
    let (ch0, _) = arr[2..].as_chunks::<2>();
    let (ch1, _) = arr[4..].as_chunks::<2>();
    unsafe {
        let d_ch0_arr = ch0.as_ptr().offset_from(arr.as_ptr().cast::<[u32; 2]>());
        let d_ch1_ch0 = ch1.as_ptr().offset_from(ch0.as_ptr());
        let db_ch1_ch0 = ch1.as_ptr().byte_offset_from(ch0.as_ptr());
        println!("d_ch0_arr={d_ch0_arr} d_ch1_ch0={d_ch1_ch0} db_ch1_ch0={db_ch1_ch0}");
    }
}
