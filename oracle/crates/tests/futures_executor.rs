use futures_channel::mpsc;
use futures_executor::{block_on, LocalPool};
use futures_util::task::LocalSpawnExt;
use futures_util::{SinkExt, StreamExt};
use std::cell::RefCell;
use std::rc::Rc;

#[test]
fn local_pool_cooperative_pipeline() {
    let mut pool = LocalPool::new();
    let spawner = pool.spawner();

    let (mut tx1, mut rx1) = mpsc::channel::<u32>(3);
    let (mut tx2, mut rx2) = mpsc::channel::<u32>(3);
    let trace = Rc::new(RefCell::new(Vec::<u32>::new()));
    let trace_clone = Rc::clone(&trace);

    spawner
        .spawn_local(async move {
            for n in 1..=6 {
                tx1.send(n).await.unwrap();
            }
        })
        .unwrap();

    spawner
        .spawn_local(async move {
            while let Some(n) = rx1.next().await {
                tx2.send(n * 10 + 1).await.unwrap();
            }
        })
        .unwrap();

    spawner
        .spawn_local(async move {
            while let Some(v) = rx2.next().await {
                trace_clone.borrow_mut().push(v);
            }
        })
        .unwrap();

    pool.run();
    assert_eq!(*trace.borrow(), vec![11, 21, 31, 41, 51, 61]);
}

#[test]
fn block_on_nested_async_blocks() {
    let val = block_on(async {
        let a = async { 20u64 }.await;
        let b = async move { a + 22 }.await;
        b
    });
    assert_eq!(val, 42);
}
