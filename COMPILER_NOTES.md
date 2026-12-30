# Blood 0.0.26 notes

Compiler bugs: none found yet. Behaviour that costs time without any warning:

- `if c { a } else { b }` as an argument or a value copies `a` or `b` when they are large. Passing a data set that way copied it in every round. Use two calls in two branches, or `std.mem.take`.
- `[left, right]` in a `for` loop copies both as well.
- `match` cannot change what it looks at, and closures for parallel loops cannot capture other closures; a small trait does the job (see `Source` in `predict.blood`).
- Large new buffers in every round cost page faults, which show up only with several threads. Keep them in the trainer.
