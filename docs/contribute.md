---
icon: lucide/hammer
---

# Contribute to the project

This guide shows how to change the code or the docs, and how to send your change.

You must have [uv](https://docs.astral.sh/uv/getting-started/installation/){:target="_blank"} and `make`. If you do not
have `make`, copy the commands from the
[Makefile](https://github.com/FBruzzesi/timebasedcv/blob/main/Makefile){:target="_blank"}.

## Prepare the change

### Open an issue

Look for your problem in the
[open issues](https://github.com/FBruzzesi/timebasedcv/issues){:target="_blank"}. If it is not there,
[open an issue](https://github.com/FBruzzesi/timebasedcv/issues/new){:target="_blank"} and describe it.

### Make a branch

1. [Fork the repository](https://github.com/FBruzzesi/timebasedcv/fork){:target="_blank"}.
2. [Clone your
    fork](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository){:target="_blank"}
    to your computer.
3. Make a new branch.

### Install the hooks

The hooks examine the format of the code at each commit:

```bash
uvx prek install
```

## Change the code

### Write the code and its tests

Make your change, and add tests to the `tests` folder.

### Format the code

Format and lint the code with [ruff](https://docs.astral.sh/ruff/){:target="_blank"}:

```bash
make lint
```

### Run the tests

Run the tests and the docstring examples:

```bash
make test
```

### Check the types

Run the type checkers:

```bash
make typing
```

## Change the docs

The docs use [Zensical](https://zensical.org/){:target="_blank"}. Their structure is
[Diátaxis](https://diataxis.fr/){:target="_blank"}: put each page in the tutorial, how-to, reference or explanation
section.

### Use simple language

Write short sentences in the active voice. Use one term for each thing. We use the writing rules of
[ASD-STE100](https://www.asd-ste100.org/){:target="_blank"} as a guide.

### Run the examples

To run an example during the build, add `exec="yes"` to its Python block. Do not write the output by hand:

````markdown
```python exec="yes" source="above" result="text" session="my-page"
print("The build adds this output to the page")
```
````

Blocks with the same `session` share their variables. To use the example data, include
`docs/snippets/data.py:3:`. The `:3:` starts at line 3, and removes the `__future__` import from the page.

The files in `docs/snippets` follow the same rules as the source code. `make lint` and `make typing` check them.

### Add a plot

Plots are static, so the pages stay small. Include `docs/snippets/show.py` at the top of the page, in a block without
`source`. Then make a matplotlib figure in one block, and show it in the next block. Always describe the plot in `alt`,
and do not refer to a color:

````markdown
```python exec="yes" html="yes" session="my-page"
show(fig, alt="Bar plot of the number of samples for each day.")
```
````

Some readers cannot see all the colors, so follow these rules:

* Use the colors `C0` and `C1`. `show.py` sets them to a dark blue and an orange, which are different for all readers.
* If two lines are near each other, use different markers or line styles also.
* Write a name on an area, or put it in the legend.

### Link to the API reference

When you write the name of a class or a method, link it to its reference:

```markdown
[`TimeBasedSplit`][timebasedcv.core.TimeBasedSplit]
```

The build fails if the name does not exist.

### Add a page

If you add a page, add it to `nav` in `zensical.toml`, and to the table in the `index.md` of its section. Start the page
with an icon from [Lucide](https://lucide.dev/icons/){:target="_blank"}. The navigation shows it:

```yaml
---
icon: lucide/rocket
---
```

### Look at the result

The docs need Python 3.11 or later. To see them in your browser:

```bash
make docs-serve
```

Then build the docs. This command fails if an example fails:

```bash
make docs-build
```

## Send the change

Commit your change, and push the branch to your fork. Then [open a pull
request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request){:target="_blank"}.
Give a summary of the change, and a link to the issue.
