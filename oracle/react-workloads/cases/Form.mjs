const schema = Array.from({length: 12}, (_, id) => ({id, count: 20, minimum: 1 + id % 3}));
const initial = {schema, cross: false, extended: true, status: 0};

function trace(update, account = () => "acme") {
  function props(i) {
    return {...initial, ...update(i)};
  }
  return {
    props,
    check(root, i) {
      const {schema, cross, extended, status} = props(i);
      const visible = schema.filter(spec => extended || spec.id < 10);
      const value = account(i);
      const validation = [value.length < 4 ? "Too short" : "", "Checking", "Available", "Taken"][status];
      if (root.querySelector("input")?.value !== value ||
          root.querySelector("output")?.textContent !== validation) {
        throw Error(`account or validation stale at step ${i}`);
      }
      const sections = root.querySelectorAll("fieldset");
      if (sections.length !== visible.length) throw Error("wrong visible section count");
      for (const [index, spec] of visible.entries()) {
        const section = sections[index];
        const fields = section.querySelectorAll("label");
        if (section.querySelector("legend")?.textContent !== String(spec.id) ||
            fields.length !== spec.count) throw Error(`wrong section ${spec.id}`);
        for (let j = 0; j < fields.length; j++) {
          const field = fields[j];
          const minimum = spec.minimum + j % 3 + (cross ? value.length % 4 : 0);
          if (field.firstChild?.textContent !== String(spec.id * 100 + j) ||
              field.querySelector("input")?.value !== "item" ||
              field.className !== (minimum <= 4 ? "valid" : "invalid") ||
              field.querySelector("small")?.textContent !== (minimum <= 4 ? "" : "Too short")) {
            throw Error(`wrong field or error at ${spec.id}.${j} on step ${i}`);
          }
        }
      }
    },
  };
}

function typing(cross) {
  const value = i => ["acme", "acm", "ac", "acm"][i % 4];
  const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value").set;
  return {
    ...trace(() => ({cross}), value),
    step(root, i) {
      const input = root.querySelector("input");
      setValue.call(input, value(i));
      input.dispatchEvent(new Event("input", {bubbles: true}));
    },
  };
}

export default {
  type: () => typing(false),
  cross: () => typing(true),
  toggle: () => trace(i => ({extended: i % 2 === 0})),
  nested: () => trace(i => ({
    schema: schema.map(spec => spec.id === 4 ? {...spec, count: 20 + i % 2} : spec),
  })),
  schema: () => trace(i => ({
    schema: schema.map(spec => ({...spec, minimum: 1 + (spec.id + i) % 3})),
  })),
  remote: () => trace(i => ({status: [0, 1, 2, 1, 3][i % 5]})),
};
