# The recording on the home page: a run stops, continues, and says what it used and when.
# VHS runs this and writes site/assets/demo.gif. That happens when the documentation is
# published, and `just record` does it on your computer. Git ignores the result.
# tests/test_demo.py runs the same lines, and compares what they print.

Output site/assets/demo.gif

Require python

Set Shell "bash"
Set FontFamily "JetBrains Mono"
Set FontSize 20
Set LetterSpacing 0
Set LineHeight 1.2
Set Width 840
Set Height 992
Set Padding 28
Set Theme "Catppuccin Mocha"
Set Framerate 12
Set TypingSpeed 25ms
Set CursorBlink false
Set WaitTimeout 10s

# Work in an empty directory, and leave the history of your own Python alone
Hide
Type "cd $(mktemp -d) && export PYTHON_HISTORY=$PWD/history && clear"
Enter
Wait
Show

Sleep 500ms
Type "python -q"
Enter
Wait /^>>>$/
Type "import json"
Enter
Type "from trailmix import TrainingRun"
Enter
Wait /^>>>$/
Type "run = TrainingRun(n=1000, seed=42, batch_size=4)"
Enter
Type "stream = run.stream()"
Enter
Sleep 500ms
Type "# Train for 120 steps, save, and stop"
Enter
Type "used = [next(stream) for _ in range(120)]"
Enter
# Python indents the next line by itself
Type "with open('run.json', 'w') as file:"
Enter
Type "json.dump(stream.state_dict(), file)"
Enter
Enter
Wait /^>>>$/
Type "exit()"
Sleep 300ms
Enter
Wait
Sleep 1500ms

Type "python -q"
Enter
Wait /^>>>$/
Type "import json"
Enter
Type "from trailmix import TrainingRun"
Enter
Wait /^>>>$/
Type "# Continue where it stopped"
Enter
Type "with open('run.json') as file:"
Enter
Type "state = json.load(file)"
Enter
Enter
Wait /^>>>$/
Type "run = TrainingRun.from_state_dict(state)"
Enter
Type "stream = run.stream(start_step=state['step'])"
Enter
Type "next(stream)"
Sleep 300ms
Enter
Wait+Screen /\(409, 170, 998, 841\)/
Sleep 2s
Type "# Which items were used at step 120?"
Enter
Type "run.locate(step=120).batches"
Sleep 300ms
Enter
Wait+Screen /\(\(409, 170, 998, 841\),\)/
Sleep 2s
Type "# When is item 998 used in the first 1000 steps?"
Enter
Type "[use.step for use in run.uses(item=998, before_step=1000)]"
Sleep 300ms
Enter
Wait+Screen /\[120, .*\]/
Sleep 8s
