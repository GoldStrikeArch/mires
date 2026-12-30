// Zod 4.6.7's core parsing. `run` does what libraries/zod/program.mjs does.

type input = {
  schema: Build.description,
  defs?: dict<Build.description>,
  values: array<Value.t>,
  repeat?: int,
  salt?: int,
  detail?: bool,
}

type output = {
  valid: int,
  invalid: int,
  issues: int,
  data: int,
  errors: int,
  results?: array<Value.t>,
}

let run = (input: input): output => {
  let schema = Build.buildAll(input.schema, input.defs->Option.getOr(dict{}))
  let detail = input.detail->Option.getOr(false)
  let results = []
  let valid = ref(0)
  let invalid = ref(0)
  let issueCount = ref(0)
  let data = ref(Digest.mix(-2128831035, input.salt->Option.getOr(0)))
  let errors = ref(data.contents)
  for _ in 1 to input.repeat->Option.getOr(1) {
    input.values->Array.forEach(value =>
      switch schema->Schema.safeParse(value) {
      | Ok(value) =>
        valid := valid.contents + 1
        data := data.contents->Digest.mixValue(value)
        if detail {
          results->Array.push(Digest.success(value))
        }
      | Error(issues) =>
        invalid := invalid.contents + 1
        issueCount := issueCount.contents + Array.length(issues)
        errors := errors.contents->Digest.mixIssues(issues)
        if detail {
          results->Array.push(Digest.failure(issues))
        }
      }
    )
  }
  let summary = {
    valid: valid.contents,
    invalid: invalid.contents,
    issues: issueCount.contents,
    data: data.contents,
    errors: errors.contents,
  }
  detail ? {...summary, results} : summary
}
