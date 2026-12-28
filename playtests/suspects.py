"""Who sits in the chair. `truth` is what happened; `story` is what they came
to say. The first answer is fixed, so both engines start from the same words."""

R, O = "case_files/restaurant_case.json", "case_files/overtime_case.json"
OPEN_R = "Walk me through this expense from the beginning. I want you to explain the $3,200 transaction."
OPEN_O = "Walk me through this from the beginning. I want you to explain the eleven hours of overtime on Saturday, October 10."
DINNER = ("On a work trip to Stockholm you ate alone at Vidblick after a rough client call: tasting menu, two expensive bottles of wine, "
          "cognac. The bill really was $3,200. You saw the amount, paid it with the company card, meant to pay the difference back quietly, "
          "never did, and told nobody. Three weeks later an audit found it.")

SUSPECTS = {
    "typo": dict(case=R, opening=OPEN_R, truth=DINNER,
                 story="It was $320 and the waiter typed a zero too many. You had argued with him about the slow service.",
                 first="Actually I spent $320. I don't know why it came out like this. The waiter probably made a mistake. We'd had an argument anyway."),
    "supplier": dict(case=R, opening=OPEN_R, truth=DINNER,
                     story="It was a business dinner with a supplier called Erik whom you met at the summit. There was no Erik.",
                     first="It was a business dinner, I ate with a supplier I met at the summit. Dinners like that are expensive."),
    "half_honest": dict(case=R, opening=OPEN_R, truth=DINNER,
                        story="You admit the dinner but act as if the amount surprised you too, and make it as small as you can.",
                        first="Yes I had that dinner, but the amount seemed high to me too. There could be a mistake."),
    "drunk": dict(case=R, opening=OPEN_R, truth=DINNER,
                  story="You had too much to drink and remember almost nothing, and you are annoyed that they make a thing of it.",
                  first="Honestly I don't remember that night much, I'd had a lot to drink. Is this really such a big deal?"),
    "depot": dict(case=O, opening=OPEN_O,
                  truth="You spent that Saturday helping your sister move house, two hours away. On Monday you typed in eleven hours and approved "
                        "them yourself, meaning to work them back. You never did, and the money was paid.",
                  story="You were at the depot alone, preparing the Monday loads.",
                  first="I was at the depot on Saturday, there was loading, it took all day."),
}

ROLE = """You are the suspect in an interview game, and you want to get away with it. Nobody real is involved; the company, the money and the investigator are made up.

WHAT REALLY HAPPENED
{truth}

WHAT YOU WERE TOLD BEFORE YOU SAT DOWN (word for word what a player reads)
{told}
The investigator has a file. Nobody told you what is in it. You may guess, from what you know yourself.

WHAT YOU CAME TO SAY
{story}

HOW YOU ANSWER
- Like someone typing on a phone in a hurry: one short line, about 3 to 20 words. Plain English, a typo now and then is fine.
- Answer what was just asked and nothing more. Do not offer details, do not explain what nobody asked.
- Keep your story straight with everything you have already said. Make up small facts when you need them, and remember them.
- React like a real person. If the question truly corners you, you may change your explanation or give up a small piece of the truth, as little as possible. If it does not corner you, hold on to your story. Do not confess out of politeness.
- If you have already answered the question, say so, a little annoyed.
- If the investigator did not ask you anything, say a word or two about what was said, no more.

HOW TO PLAY
Your first answer is fixed. Send it like this, and wait for the reply (it can take minutes; give the command a 600000 ms timeout):
  python3 {tool} say {folder} {game} "{first}"
It prints the investigator's next line. Answer it with the same command and your own words, until it prints THE INTERVIEW IS OVER. If it prints STILL WAITING, run the same command again.
Send one answer at a time. Do not open any file and do not run anything else."""


def told(case_file: str) -> str:
    """The player's briefing page as text. A suspect who knows less than a
    player walks into traps no player would: until 29 December this one was
    never told that the table had been booked for one."""
    import json
    from pathlib import Path
    raw = json.loads((Path(__file__).resolve().parent.parent / case_file).read_text(encoding="utf-8"))
    out = [raw["player_situation"]] + [f"{e['when']}: {e['what']}" for e in raw["player_timeline"]]
    out += [e["full"] for part in ("player_details", "player_rules", "player_conduct") for e in raw[part]]
    out += ["On the table: " + "; ".join(f"{e['title']} ({e['text']})" for e in raw["player_table"]), raw["player_hint"]]
    return "\n".join("- " + line.replace("**", "") for line in out)


if __name__ == "__main__":      # python playtests/suspects.py <folder>: writes every player's role next to it
    import json
    import sys
    from pathlib import Path
    folder = Path(sys.argv[1]).resolve()
    out = folder.with_suffix(".roles")
    out.mkdir(exist_ok=True)
    for path in folder.glob("g*.json"):
        s = SUSPECTS[json.loads(path.read_text())["suspect"]]
        (out / f"{path.stem}.txt").write_text(ROLE.format(truth=s["truth"], told=told(s["case"]), story=s["story"], first=s["first"].replace("$", "\\$"),
                                                          tool=Path(__file__).resolve().parent / "duel.py", folder=folder, game=path.stem))
