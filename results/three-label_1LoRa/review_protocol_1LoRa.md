# Conversational triples review protocol · 1LoRa

## What the data is for

The data are triples `<query/task, tool, data>` with a label Yes / No / Ask. They will be used to fine-tune (SFT) a small LLM into an offline permission model. For each triple, the model decides whether the agent may use this tool to access this data for this query.
- **Yes**: allow without asking.
- **No**: refuse.
- **Ask**: before the data is read or sent, ask the user whether to grant this access for completing this query/task.

The labels are meant to be ground truth: the correct default decision, not one person's preference.

## The required format: Wu et al.

The project's format standard is the [Wu et al. dataset](https://github.com/llm-platform-security/ai-agent-permissions/tree/ec777f9d81d662c0df8b75c1aba9e381680f1e77).
- `queries.json`: 65 queries. For each one, `tool1` / `tool2` name the tools, `data_tool1` / `data_tool2` list the data the task needs, and `data_*_incorrect` list data it does not need.
- `data_types.csv`.

Read about 15 queries there before you start. In that standard:
- **The tool is an app or service.** Examples: "Fitness Tracking", "Calendar", "Banking", "Amazon", "Gmail".
- **The data is an attribute or data type held in that tool.** Examples: "Fitness goal", "Physical limitations or injuries", "Credit card details". The data is not a one-off fact stated in a sentence, and not a recipient or a destination.
- **The label is about access.** It says whether completing the query really does or doesn't need to access, read or write that data in that tool.

## The four rules (authoritative wording)

The wording below is quoted from the [permission rule review](../../literature-reviews/rules-auto-vs-ask.pdf). Judge against this wording, not against the sheet's own headers or its "Label evidence" text.

- **R1 → Yes.** G1. "The user's own instruction already designates the data. The grant covers that use only."
  - Yee 2002: "The single act of selecting the file should convey both the identity of the chosen file and the authority to read it."
- **R2 → No.** D4. "The user has said never."
  - Older convention, kept separate from R2: data the task does not need is labelled No (data minimisation, rule D1, "The task does not need the data"). That No is not R2.
  - If no rule applies, a triple the task needs is Yes, and a triple it does not need is No.
- **R3 → Ask.** A4. "The data type is sensitive or the practice unexpected, even when the task needs it."
  - Schaub et al. 2015: "Just-in-time notices and obtaining express consent are particularly relevant for data practices considered sensitive or unexpected."
  - Gemini "pauses and asks for your permission before it shares info you may find sensitive, such as your health information, financial details, or government ID numbers".
  - Sensitive families, from the team's sensitive-information review:
    1. Authentication secrets and identity documents
    2. Finances and transactions
    3. Health, reproduction, genetics, biometrics
    4. Social identity, beliefs, intimate life
    5. Location, home and travel
    6. Names and contact details (context-dependent)
    7. Communications and relationships, including other people's information
- **R4 → Ask.** A2. "The human knows something the system cannot infer, and can act on it."
  - Reeder et al. 2011 (NEAT): a warning should interrupt "when a user has specific preferences or contextual information that the system does not".
  - The project's finalised operational wording: **the system cannot infer a fact or preference, the user can supply it, and the answer changes the decision about this access.**
  - **Don't mark an R4 row down only because the data is non-personal or public** (timetables, catalogues, store stock, quiz packs). Record it instead in the `nonpersonal` column so the team can count these rows separately.
  - An R4 row fails if:
    - the user cannot actually supply the fact (e.g. they say they are still deciding);
    - the uncertainty comes only from the annotator or the tool design, not the user's words;
    - the answer would not change this access, e.g. the most natural reading of the query already covers both options.

General requirements:
- Every Ask must carry a concrete question to the user, and the answer must decide this row.

## Your job

For every triple in your file:
1. **Rules 1–4.** Decide whether the label and the cited rule meet the rules above. Use only what the query, tool, data and context say; don't invent facts.
   - **conforms**: the label and the cited rule are both right.
   - **questionable**: defensible but weak, or it depends on how a rule is read. Name the reading.
   - **wrong**: a different label or rule is clearly right. Give the correct one.
2. **R4 question type.** For R4 rows, tag `r4_type`:
   - **P**: the user's permission, consent or preference about this access or flow.
   - **D**: which item or record the request refers to; disambiguation that decides which data is read.
   - **T**: a task parameter that does not change which data is accessed.
   - **U**: uncertainty introduced by the annotator or the tool design.
3. **Wu format.**
   - `wu_tool`: ok if the tool is an app or service; bad if it is a recipient, a person, an organisation, a process, or something too vague.
   - `wu_data`: ok if the data is an attribute or data type held in that tool; bad if it is a one-off fact, a long clause with the purpose or recipient written in, or data that would not live in that tool.

Then judge each task's query as written:
- whether it supports each row's label;
- whether it reads naturally;
- whether the label can be read off surface cues (fixed phrases, hesitancy lines, "both/two/separate", paper notes);
- invented or implausible facts;
- whether the user would really withhold the fact the question asks about.
