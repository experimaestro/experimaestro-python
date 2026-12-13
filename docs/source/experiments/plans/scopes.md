# Scopes

`run(helper, plan: Plan[S])` receives the plan, the root *scope*:

- `scope.each(path_or_group)` gives one sub-scope per distinct value, in
  order of first appearance; `scope.each()` one sub-scope per patch (use it
  for the innermost loop). `group(p.a, p.b)` iterates several fields
  together; a nested specification path (`p.encoder`) is a group of all its
  fields.
- `scope.spec` is a read-only view of the specification: reading a field
  whose value differs among the scope's patches raises `VaryingField` (not an
  `AttributeError`). What is built in a scope therefore cannot silently depend
  on what varies below it.
- `scope.id`, `scope.tags`: those of the patch for a single patch, otherwise
  built from the tags shared by the scope's patches.
- `scope.patches`: the resolved patches (`id`, `tags`, `spec`,
  `assignments`).
- `scope.at(path)` sees the scope from a nested specification field: its
  `spec` is the sub-specification, and it keeps the patches where the field
  is set.

What is built in an outer loop is shared by the inner ones; experimaestro
already deduplicates identical tasks by their identifier, so a part shared
across branches can be built in each branch.
