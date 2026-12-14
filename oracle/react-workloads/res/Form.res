type sectionSpec = {id: int, count: int, minimum: int}

module Field = {
  @react.component
  let make = (~id: int, ~minimum: int) => {
    let (value, setValue) = React.useState(() => "item")
    let valid = value->String.length >= minimum
    let change = event => {
      let text = ReactEvent.Form.target(event)["value"]
      setValue(_ => text)
    }
    <label className={valid ? "valid" : "invalid"}>
      {React.int(id)}
      <input value onChange=change />
      <small>{React.string(valid ? "" : "Too short")}</small>
    </label>
  }
}

module Section = {
  @react.component
  let make = (~id: int, ~count: int, ~minimum: int) => {
    let fields = Array.fromInitializer(~length=count, i => {
      let field = id * 100 + i
      <Field key={Int.toString(field)} id=field minimum={minimum + mod(i, 3)} />
    })
    <fieldset><legend>{React.int(id)}</legend>{React.array(fields)}</fieldset>
  }
}

@react.component
let make = (~schema: array<sectionSpec>, ~cross: bool, ~extended: bool, ~status: int) => {
  let (value, setAccount) = React.useState(() => "acme")
  let change = event => {
    let text = ReactEvent.Form.target(event)["value"]
    setAccount(_ => text)
  }
  let extra = cross ? mod(value->String.length, 4) : 0
  let sections = schema->Array.filter(spec => extended || spec.id < 10)->Array.map(spec =>
    <Section key={Int.toString(spec.id)} id={spec.id} count={spec.count} minimum={spec.minimum + extra} />
  )
  let validation = switch status {
  | 1 => "Checking"
  | 2 => "Available"
  | 3 => "Taken"
  | _ => value->String.length < 4 ? "Too short" : ""
  }
  <form>
    <label>{React.string("Account")}<input value onChange=change /></label>
    <output>{React.string(validation)}</output>
    {React.array(sections)}
  </form>
}
