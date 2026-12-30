pub fn show() {
    let mut v = vec![[1u8, 2, 3], [4, 5, 6]];
    v.push([7, 8, 9]);
    println!("{v:?}");
}
