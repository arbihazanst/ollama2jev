# Dataset Attribution and Licensing

## OpenDecisions

This experiment evaluates Ollama2Jev using OpenDecisions
version 1.0.1, an external validation benchmark containing
2,352 typed decision tasks.

Authors:
- Jonathan Geuter
- Andrew Cheng
- David Alvarez-Melis

Dataset revision:
ff0b640be2b72c7d06d9d656a34ad6eed79ec7fe

Dataset SHA-256:
78614972006c5e5efbbfc121ce31e15cf576ef6c0cdf24a229b33d34d2bfcda6

## License

OpenDecisions is licensed under Creative Commons
Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).

https://creativecommons.org/licenses/by-sa/4.0/

Individual items derived from external sources retain
their respective source terms:

- Chatbot Arena 55k: Apache-2.0
- Dolly: CC BY-SA 3.0
- GSM8K: MIT
- MATH-500: MIT

The upstream score.py and predict_letters.py utilities
are licensed under the MIT License.

The original dataset records their source and license
information in the provenance field.

Dataset-derived artifacts remain subject to the
applicable upstream and item-level licensing terms.
This notice does not replace those terms.

The original Ollama2Jev software remains subject to
the repository's applicable software license.

## Experimental Use

OpenDecisions was used exclusively for evaluation,
not for training or fine-tuning.

The E6 experiment evaluates 11 generative language
models under three inference methods: Z0, Z1 and Z5.

The 600-task diagnostic subset and its disjoint
1,752-task complement were merged into a complete
2,352-task benchmark.

The original dataset was not modified.

For probability analysis, six sparse reference
distributions were zero-completed for one omitted
declared label. This transformation was restricted
to analysis and is documented in the reference audit.
A sensitivity analysis excluding those six items
was also conducted.

## Citation

Geuter, J., Cheng, A., and Alvarez-Melis, D. (2026).
Releasing the Inner Jev: A Simple Recipe for Open
Decision Models. arXiv:2610.17205.

https://arxiv.org/abs/2610.17205

```bibtex
@misc{geuter2026releasinginnerjevsimple,
  title={Releasing the Inner Jev: A Simple Recipe for Open Decision Models},
  author={Jonathan Geuter and Andrew Cheng and David Alvarez-Melis},
  year={2026},
  eprint={2610.17205},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2610.17205}
}
