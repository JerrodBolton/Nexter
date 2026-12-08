# Labeling rules

Each message in `data/intents.csv` gets exactly one label: the thing the user most wants Nexter to do.

| Label | Use it when the user wants… |
|---|---|
| `reminder` | to be told about a specific task, event, or deadline at a later time. |
| `learning_help` | an explanation, definition, or help understanding a topic or error. |
| `planning` | to organize, order, schedule, or break down tasks or time. |
| `motivation` | encouragement, reassurance, or help with low energy, doubt, or stress. |

## Ambiguous requests

Label by what is being asked for, not by keywords.

- **"Remind me" without a task or time** is not a reminder. "Remind me why I started learning to code" asks for encouragement, so it is `motivation`.
- **"Help me remember X"** for a concrete task is a `reminder`.
- **"Help me understand X"** is `learning_help`. **"Help me plan / organize / prioritize X"** is `planning`.
- **Recurring schedules** ("every Sunday, help me plan my week") combine a reminder and planning. Leave these out of version one, or label them by the main request and note them as known overlaps.
- **Stress plus a task list** ("I'm overwhelmed, help me organize my week") is `planning` when the user asks for an action on tasks, and `motivation` when they only describe how they feel.
- **Questions about the user's own code or homework** ("Why does my loop run one extra time?") are `learning_help`.
- **Out-of-scope messages** (greetings, small talk, unrelated questions) are not added. The model cannot reject them yet; see Known limitations in the README.

## Data hygiene

- No private information: names of real people, contact details, or real personal messages.
- Vary wording, length, and topic instead of repeating one template.
- Paraphrases of the same request share a value in the optional `group` column so they stay in the same split.
- Exact duplicates (ignoring case and punctuation) are dropped automatically. Duplicates with different labels stop the loader with an error.
