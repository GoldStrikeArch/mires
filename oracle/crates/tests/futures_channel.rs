use futures_channel::{mpsc, oneshot};
use futures_executor::{block_on, LocalPool};
use futures_util::task::LocalSpawnExt;
use futures_util::{SinkExt, StreamExt};

#[test]
fn mpsc_bounded_unbounded_and_backpressure() {
    let mut pool = LocalPool::new();
    let spawner = pool.spawner();

    let (mut tx, mut rx) = mpsc::channel::<u32>(2);
    spawner
        .spawn_local(async move {
            for i in 1..=10 {
                tx.send(i * i).await.unwrap();
            }
        })
        .unwrap();

    let out = pool.run_until(async move {
        let mut items = Vec::new();
        while let Some(v) = rx.next().await {
            items.push(v);
        }
        items
    });
    assert_eq!(out, vec![1, 4, 9, 16, 25, 36, 49, 64, 81, 100]);

    let (utx, mut urx) = mpsc::unbounded::<&str>();
    utx.unbounded_send("alpha").unwrap();
    utx.unbounded_send("beta").unwrap();
    drop(utx);
    let words: Vec<&str> = block_on(async move {
        let mut v = Vec::new();
        while let Some(w) = urx.next().await {
            v.push(w);
        }
        v
    });
    assert_eq!(words, vec!["alpha", "beta"]);
}

#[test]
fn oneshot_send_and_cancel() {
    let (tx, rx) = oneshot::channel::<String>();
    tx.send("hello".to_owned()).unwrap();
    assert_eq!(block_on(rx).unwrap(), "hello");

    let (tx2, rx2) = oneshot::channel::<u32>();
    drop(tx2);
    assert!(block_on(rx2).is_err());

    let (tx3, rx3) = oneshot::channel::<u32>();
    assert!(!tx3.is_canceled());
    drop(rx3);
    assert!(tx3.is_canceled());
    assert_eq!(tx3.send(7), Err(7));
}
