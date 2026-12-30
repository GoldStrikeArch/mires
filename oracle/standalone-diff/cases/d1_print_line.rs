pub fn show() {
    for y in 1..3 {
        for x in 1..4 {
            print!("{} ", x * y);
        }
        println!();
    }
    println!("done");
}
