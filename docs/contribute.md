# Contribute to the project

This guide shows how to change the code or the docs, and how to send your change.

You must have [uv](https://docs.astral.sh/uv/getting-started/installation/){:target="_blank"} and `make`. If you do not have
`make`, copy the commands from the
[Makefile](https://github.com/FBruzzesi/timebasedcv/blob/main/Makefile){:target="_blank"}.

## Prepare the change

1. Look for your problem in the
    [open issues](https://github.com/FBruzzesi/timebasedcv/issues){:target="_blank"}. If it is not there,
    [open an issue](https://github.com/FBruzzesi/timebasedcv/issues/new){:target="_blank"} and describe it.
2. [Fork the repository](https://github.com/FBruzzesi/timebasedcv/fork){:target="_blank"}.
3. [Clone your fork](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository){:target="_blank"}
    to your computer.
4. Make a new branch.
5. Install the hooks. They examine the format of the code at each commit:

    ```bash
    uvx prek install
    ```

## Change the code

1. Make your change, and add tests to the `tests` folder.
2. Format and lint the code with [ruff](https://docs.astral.sh/ruff/){:target="_blank"}:

    ```bash
    make lint
    ```

3. Run the tests and the docstring examples:

    ```bash
    make test
    ```

4. Run the type checkers:

    ```bash
    make typing
    ```

## Change the docs

The docs use [Zensical](https://zensical.org/){:target="_blank"}. Their structure is
[Diátaxis](https://diataxis.fr/){:target="_blank"}: put each page in the tutorial, how-to, reference or explanation
section.

1. Write short sentences in the active voice. Use one term for each thing. We use the writing rules of
    [ASD-STE100](https://www.asd-ste100.org/){:target="_blank"} as a guide.
2. To run an example during the build, add `exec="yes"` to its Python block. Do not write the output by hand:

    ````markdown
    ```python exec="yes" source="above" result="text" session="my-page"
    print("The build adds this output to the page")
    ```
    ````

    Blocks with the same `session` share their variables. To use the example data, include `docs/snippets/data.py`.

3. If you add a page, add it to `nav` in `zensical.toml`.
4. Look at the result. `make` uses Python 3.12 for the docs, in the `.venv-docs` environment:

    ```bash
    make docs-serve
    ```

5. Build the docs. This command fails if an example fails:

    ```bash
    make docs-build
    ```

## Send the change

1. Commit your change, and push the branch to your fork.
2. [Open a pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request){:target="_blank"}.
    Give a summary of the change, and a link to the issue.
