use futures_channel::oneshot;
use futures_executor::block_on;
use futures_util::future::{self, FutureExt, TryFutureExt};
use futures_util::stream::{self, StreamExt, TryStreamExt};
use std::pin::Pin;
use std::task::{Context, Poll};

struct Countdown {
    remaining: u32,
    acc: u32,
}

impl std::future::Future for Countdown {
    type Output = u32;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.remaining == 0 {
            Poll::Ready(self.acc)
        } else {
            self.acc += self.remaining;
            self.remaining -= 1;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

async fn double_async(x: u32) -> u32 {
    let base = Countdown {
        remaining: 3,
        acc: 0,
    }
    .await;
    x * 2 + base
}

#[test]
fn async_await_join_select_and_try_join() {
    let result = block_on(async {
        let (a, b, c) = future::join3(double_async(5), double_async(10), future::ready(7u32)).await;
        assert_eq!((a, b, c), (16, 26, 7));

        let ok_res: Result<(u32, u32), &str> = future::try_join(
            future::ok::<u32, &str>(10).map_ok(|v| v + 1),
            future::ok::<u32, &str>(20).and_then(|v| future::ok(v * 2)),
        )
        .await;
        assert_eq!(ok_res, Ok((11, 40)));

        let (tx, rx) = oneshot::channel::<u32>();
        tx.send(99).unwrap();
        let selected = future::select(rx, future::pending::<u32>()).await;
        match selected {
            future::Either::Left((val, _)) => val.unwrap(),
            future::Either::Right(_) => unreachable!(),
        }
    });
    assert_eq!(result, 99);
}

#[test]
fn streams_combinators_and_boxed_futures() {
    let (sum, evens, collected_ok) = block_on(async {
        let s = stream::iter(1u32..=10)
            .filter(|&x| future::ready(x % 2 == 0))
            .map(|x| x * x);
        let evens: Vec<u32> = s.collect().await;

        let sum = stream::iter(evens.iter().copied())
            .fold(0u32, |acc, x| future::ready(acc + x))
            .await;

        let futs: Vec<future::BoxFuture<'static, u32>> =
            (1u32..=4).map(|n| double_async(n).boxed()).collect();
        let joined = future::join_all(futs).await;
        assert_eq!(joined, vec![8, 10, 12, 14]);

        let try_res: Result<Vec<u32>, &str> = stream::iter([Ok(1u32), Ok(2), Ok(3)])
            .try_filter_map(|v| future::ok(if v >= 2 { Some(v * 10) } else { None }))
            .try_collect()
            .await;

        (sum, evens, try_res.unwrap())
    });

    assert_eq!(evens, vec![4, 16, 36, 64, 100]);
    assert_eq!(sum, 220);
    assert_eq!(collected_ok, vec![20, 30]);
}
