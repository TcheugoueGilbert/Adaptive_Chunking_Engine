# Atlas Notes CLI

Atlas Notes is a small command-line tool for keeping plain-text notes in a searchable local index. It is designed for people who live in the terminal and want fast capture without a heavy application.

## Installation

Atlas Notes requires Python 3.10 or newer. Install it from the package index with `pip install atlas-notes`. After installation, run `atlas --version` to confirm that the command is available on your path.

### Docker

If you prefer containers, pull the image and mount your notes directory as a volume. The container stores its index in `/data/index`, so mounting that folder keeps the index between runs.

```bash
docker pull atlas/notes:latest
docker run --rm -v "$HOME/notes:/data" atlas/notes:latest atlas search "quarterly plan"
```

## Quick start

Create your first note with `atlas new "Weekly review"`. The tool opens your default editor, and when you save and close it the note is indexed automatically. Notes are stored as ordinary Markdown files, so you can edit them with any other tool at any time.

- `atlas new <title>` creates a note.
- `atlas search <query>` runs a full-text search.
- `atlas tag <id> <tag>` adds a tag to an existing note.
- `atlas export --format json` writes every note to a single file.

## Configuration

Atlas reads its settings from `~/.config/atlas/config.toml`. Every option has a sensible default, so the file is optional.

### Index options

The `index.refresh_seconds` option controls how often the background watcher rescans the notes folder. The default is 30 seconds. Lowering it makes new files appear in search results sooner, at the cost of more disk activity. The `index.max_note_kb` option skips files larger than the given size, which protects the index from accidentally pasted log files.

### Editor options

Set `editor.command` to the program that should open when you create a note. If it is not set, Atlas falls back to the `EDITOR` environment variable and then to `vi`.

## Troubleshooting

If search returns nothing for a note you just wrote, check that the watcher is running with `atlas status`. A stopped watcher is the most common cause of missing results. Running `atlas reindex` rebuilds the whole index from scratch and normally takes a few seconds for a thousand notes.

## License

Atlas Notes is released under the MIT license. Contributions are welcome through pull requests on the project repository.
