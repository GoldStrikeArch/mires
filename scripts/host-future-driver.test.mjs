import assert from "node:assert/strict";
import test from "node:test";

import "../runtime/shim.js";

test("host_spawn polls synchronously, coalesces microtask wakes, and drops once on ready", async () => {
  const future = { id: 1 };
  let state;
  let waker;
  let polls = 0;
  let drops = 0;

  globalThis.__rt.host_spawn(
    future,
    (nextState, nextWaker) => {
      state = nextState;
      waker = nextWaker;
      polls += 1;
      assert.strictEqual(nextState.future, future);
      return polls >= 2;
    },
    (nextState) => {
      drops += 1;
      assert.strictEqual(nextState, state);
      assert.strictEqual(nextState.future, future);
    },
  );

  assert.equal(polls, 1);
  assert.equal(drops, 0);
  assert.equal(state.done, false);

  waker.vtable.wake_by_ref(waker.data);
  waker.vtable.wake_by_ref(waker.data);
  await Promise.resolve();

  assert.equal(polls, 2);
  assert.equal(drops, 1);
  assert.equal(state.done, true);
  assert.equal(state.future, undefined);

  // Wakes after completion are no-ops.
  waker.vtable.wake_by_ref(waker.data);
  await Promise.resolve();
  assert.equal(polls, 2);
  assert.equal(drops, 1);
});

test("a throwing host_spawn poll drops its future before propagating", async () => {
  const future = { retained: true };
  const reason = { reason: "poll threw" };
  const order = [];
  let state;
  let waker;
  let polls = 0;
  let drops = 0;

  let thrown;
  try {
    globalThis.__rt.host_spawn(
      future,
      (nextState, nextWaker) => {
        state = nextState;
        waker = nextWaker;
        polls += 1;
        order.push("poll");
        throw reason;
      },
      (nextState) => {
        drops += 1;
        order.push("drop");
        assert.strictEqual(nextState, state);
        assert.strictEqual(nextState.future, future);
      },
    );
  } catch (error) {
    thrown = error;
  }

  assert.strictEqual(thrown, reason);
  assert.deepEqual(order, ["poll", "drop"]);
  assert.equal(polls, 1);
  assert.equal(drops, 1);
  assert.equal(state.done, true);
  assert.equal(state.future, undefined);

  waker.vtable.wake_by_ref(waker.data);
  await Promise.resolve();
  assert.equal(polls, 1);
  assert.equal(drops, 1);
});

test("a throwing Promise poll drops its future before rejecting", async () => {
  const future = { retained: true };
  const reason = { reason: "poll threw" };
  const order = [];
  let state;
  let waker;
  let polls = 0;
  let drops = 0;

  const promise = globalThis.__rt.host_future_promise(
    future,
    (nextState, nextWaker) => {
      state = nextState;
      waker = nextWaker;
      polls += 1;
      order.push("poll");
      assert.strictEqual(state.future, future);
      throw reason;
    },
    (nextState) => {
      drops += 1;
      order.push("drop");
      assert.strictEqual(nextState, state);
      assert.strictEqual(nextState.future, future);
    },
  );

  const outcome = await promise.then(
    (value) => ({ status: "resolved", value }),
    (error) => {
      order.push("reject");
      return { status: "rejected", error };
    },
  );

  assert.equal(outcome.status, "rejected");
  assert.strictEqual(outcome.error, reason);
  assert.deepEqual(order, ["poll", "drop", "reject"]);
  assert.equal(polls, 1);
  assert.equal(drops, 1);
  assert.equal(state.done, true);
  assert.equal(state.future, undefined);

  waker.vtable.wake_by_ref(waker.data);
  await Promise.resolve();
  assert.equal(polls, 1);
  assert.equal(drops, 1);
});
