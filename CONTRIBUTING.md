# Contributing

Forks are welcome, and you do not have to ask. Phigan is under Apache-2.0: keep the `LICENSE` and `NOTICE` files and say what you changed.
If you publish your own model, please give it its own name (for example "Phigan-medical") so that results are not mixed up.

Want to improve this repository itself?

* **A picture that is read wrongly.** Open an issue with the picture, what Phigan printed and what it says. Only share pictures you may share,
  and nothing with personal data.
* **Code.** Open a pull request. Run `python -m pytest` first. If you change how text is read, run `phigan_training.evaluate` on your own labelled
  pictures before and after, and give both numbers.
* **A better model.** Say what it was trained on and under which licence. Data that may not be used for training, and answers of closed services
  whose terms forbid it, cannot be accepted.

Please do not train on pictures you later use to measure. Keep a part of your data locked away and open it once.
