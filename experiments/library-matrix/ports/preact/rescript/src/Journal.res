// The effects, lifecycles and refs that the driver reports.
let entries: ref<array<string>> = ref([])
let record = entry => entries.contents->Array.push(entry)
