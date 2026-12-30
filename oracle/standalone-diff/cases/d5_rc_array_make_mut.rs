use std::rc::Rc;
pub fn show() {
    let mut board: Rc<[[u8; 3]; 3]> = Rc::new([[0; 3]; 3]);
    let before = Rc::clone(&board);
    Rc::make_mut(&mut board)[1][1] = 7;
    println!("{:?} {:?}", board, before);
}
