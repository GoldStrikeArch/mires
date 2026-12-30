// Preact's renderer and hooks in Go, with the app and driver of libraries/preact.
package main

import "github.com/gopherjs/gopherjs/js"

func run(arguments *js.Object) js.S {
	input := &input{Object: arguments}
	seed(input.seed+input.salt, 1+input.salt)
	journal = nil
	installScheduler()
	out, err := newSession(input).run()
	if err != nil {
		panic(err)
	}
	return out
}

func main() {
	js.Module.Get("exports").Set("run", run)
}
