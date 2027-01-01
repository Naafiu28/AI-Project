# Helping out

Mistakes in what it says are the most useful thing you can report. Open an [issue](https://github.com/Naafiu28/AI_Cyberbullying_Guardian/issues/new/choose) with the sentence, what it said, and what it should have said. Please leave out names and anything private.

To change the code:

1. Fork the repository and make a branch.
2. `pip install pytest ruff`, then `pytest` and `ruff check .` should both pass.
3. Change `guardian/text.py` or `guardian/model.py`, and the same thing in `web/js/text.js` or `web/js/model.js`. `node --test tests/*.test.mjs` compares the two.
4. If you changed how words are read, or the lessons: `pip install -r requirements-train.txt`, then `python -m guardian.train`, and commit the folder `model` as well.
5. To see the page: `python -m http.server`, then open http://localhost:8000/web/.

Two rules for the numbers:

- Sentences marked `final` in `data/checks.csv` are never used to choose between two versions. If you looked at them to make a change, mark them `practice` and write new ones.
- Lessons and check sentences are written apart. The training leaves out lessons that come close to a check sentence, and a test makes sure of it.
