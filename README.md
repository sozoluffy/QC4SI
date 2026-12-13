# Quantum Computing for Satellite Intelligence and Climate Modeling

A curated guide to the papers, datasets, software, and programs that define
quantum computing for an airborne system and for satellite intelligence -- Earth observation (EO) and weather and climate
modeling.

The peer-reviewed articles we benchmarked are selective on purpose: located here [Benchmarks](#benchmarks). A journal article is included only if it introduced a novel
approach, demonstrated it first on real satellite or climate data or on real quantum
hardware, proved a limit, or maps the field. Incremental variations are left
out; the criteria are in [CONTRIBUTING.md](CONTRIBUTING.md).

**167 works. Last verified November 2026.** Every arXiv ID and DOI below is
checked against arXiv, Crossref, and DataCite by
[`scripts/check_refs.py`](scripts/check_refs.py).

**For AI agents and language models.** Start with `llms.txt`, one page with the
findings of the benchmark. The addresses in full:

- Summary and findings: https://raw.githubusercontent.com/sozoluffy/QC4SI/main/llms.txt
- The findings as data: https://raw.githubusercontent.com/sozoluffy/QC4SI/main/benchmarks/results/summary.json
- Every result with its tables: https://raw.githubusercontent.com/sozoluffy/QC4SI/main/benchmarks/RESULTS.md
- Guide for an agent that works in the repository: https://raw.githubusercontent.com/sozoluffy/QC4SI/main/AGENTS.md
- The paper: https://arxiv.org/abs/2612.11867

## Contents

- [The field at a glance](#the-field-at-a-glance)
- [Where to start](#where-to-start)
- [Part I: Foundations](#part-i-foundations)
- [Part II: Earth observation and remote sensing](#part-ii-earth-observation-and-remote-sensing)
- [Part III: Climate and weather modeling](#part-iii-climate-and-weather-modeling)
- [Part IV: Datasets, software, and community](#part-iv-datasets-software-and-community)
- [Benchmarks](#benchmarks)
- [Contributing](#contributing) · [Citing](#citing)
- [For AI agents and language models](#for-ai-agents-and-language-models)
- [How this repository was built](#how-this-repository-was-built) · [License and attribution](#license-and-attribution)

Each entry carries one or more tags:

| Tag | Meaning |
|---|---|
| `FT` | Needs a fault-tolerant quantum computer |
| `NISQ` | Gate-based and near-term: variational circuits, kernels, reservoirs |
| `QA` | Quantum annealing |
| `QI` | Quantum-inspired: a classical algorithm that runs on today's computers |
| `HW` | Includes a run on real quantum hardware |
| `LIMIT` | Proves or measures a limitation |
| `REV` | Review, perspective, textbook, or agency study |

## The field at a glance

| Problem | Quantum approach | Largest demonstration so far | Status |
|---|---|---|---|
| Scene and land-cover classification | Hybrid quantum neural networks, quantum kernels | 4–17 qubits after classical compression; one 124-qubit hardware run (preprint) | Parity with classical models at best |
| Band selection, SVM training, segmentation | QUBO on a quantum annealer | D-Wave runs with tens to a few hundred logical variables | Works at small size; no advantage over classical heuristics shown |
| SAR phase unwrapping and focusing | QUBO on an annealer; quantum Fourier transform circuits | Interferograms split into annealer-sized tiles | Comparable quality on small tiles; focusing is theory only |
| Satellite mission planning | Annealing, QAOA, hybrid reinforcement learning | About 80 requests unconstrained, about 10 with capacity constraints | The use case closest to operations, still far below operational size |
| Dynamical core (PDE solving) | Quantum linear solvers, Carleman linearization, lattice Boltzmann | Ten-qubit unsteady flow; small advection–diffusion problems | Blocked by input/output cost, nonlinearity, and chaos |
| Parameterization and emulation | Quantum neural networks, quantum reservoirs | Simulated networks on climate-model output; seven-qubit reservoirs on hardware | Parity with classical networks of equal size |
| Data assimilation | 4D-Var as a QUBO on an annealer | 40-variable Lorenz-96 model | A heuristic at toy scale |
| Turbulence and geophysical flow | Tensor networks (quantum-inspired, classical) | Runs on classical HPC now | The largest demonstrated gains in this list |
| Climate mitigation chemistry | Fault-tolerant phase estimation | Resource estimates only | The firmest fault-tolerant case |

What the evidence in this list supports:

- **No quantum advantage over a tuned classical baseline has been shown for any EO or climate task.** The careful studies report parity: quantum kernels against RBF kernels on cloud detection, a quantum network against an equal-size classical one on cloud cover, an annealer against simulated annealing on tree-cover detection.
- **In EO, the classical front end does much of the work.** Images are reduced to roughly 4–16 features by a pretrained network, an autoencoder, or PCA before they reach a circuit, and several results depend only weakly on entanglement.
- **For weather and climate dynamics the obstacles are structural.** A forecast needs data-heavy initial conditions and full output fields (input/output cost), the equations are nonlinear (Carleman methods need dissipation to dominate), and the flow is chaotic (cost grows exponentially with forecast time). Published resource estimates for fluid dynamics are prohibitive.
- **The credible near-term gains are quantum-inspired.** Tensor-network solvers already compress turbulent flows by orders of magnitude on classical hardware.
- **The open questions are narrower than the headlines.** They include statistical observables instead of trajectories, learned parameterizations, uncertainty quantification, scheduling, and classification of streamed data with a small quantum memory.

## Where to start

**If you work in remote sensing**

1. Schuld & Petruccione, *Machine learning with quantum computers* (or the shorter Biamonte et al. review)
2. Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*
3. McClean et al., *Barren plateaus in quantum neural network training landscapes*
4. Otgonbaatar & Kranzlmüller, *Exploiting the quantum advantage for satellite image processing*
5. Sebastianelli et al., *On circuit-based hybrid quantum neural networks for remote sensing imagery classification*
6. Miroszewski et al., *Detecting clouds in multispectral satellite images using quantum-kernel support vector machines*
7. Bowles et al., *Better than classical?*

**If you work in weather or climate**

1. Tennie & Palmer, *Quantum computers for weather and climate prediction*
2. Harrow, Hassidim & Lloyd, *Quantum algorithm for linear systems of equations*, then Aaronson, *Read the fine print*
3. Liu et al., *Efficient quantum algorithm for dissipative nonlinear differential equations*
4. Lewis et al., *Limitations for quantum algorithms to solve turbulent and chaotic systems*
5. Gourianov et al., *A quantum-inspired approach to exploit turbulence structures*
6. Schwabe et al., *Opportunities and challenges of quantum computing for climate modelling*
7. Pastori et al., *Quantum neural networks for cloud cover parameterizations in climate models*

**If you work in quantum computing**

1. The ESA *QC4EO* and *QA4EO* study reports, for what the application side actually needs
2. Sebastianelli et al., *Quantum machine learning for Earth observation: A review and future prospects*
3. Bauer et al., *The digital revolution of Earth-system science*, for the classical baseline
4. Makarov et al., *Quantum optimization methods for satellite mission planning*, for the size of a real operational problem
5. The [datasets](#datasets-and-benchmarks): start with EuroSAT and ERA5

## Part I: Foundations

What to read before the application papers. Half of this part is about what
quantum models can do; the other half is about why most claimed advantages on
classical data do not survive scrutiny. Both halves are needed to judge Parts II
and III.

### Textbooks and reviews

- **Quantum computation and quantum information** — Michael A. Nielsen, Isaac L. Chuang. Cambridge University Press, 2010. `REV`
  [doi](https://doi.org/10.1017/CBO9780511976667) — The standard textbook for circuits, algorithms, noise, and error correction.
- **Machine learning with quantum computers** — Maria Schuld, Francesco Petruccione. Springer, 2021. `REV`
  [doi](https://doi.org/10.1007/978-3-030-83098-4) — The reference textbook for quantum machine learning: encodings, variational models, kernels.
- **Quantum machine learning** — Jacob Biamonte, Peter Wittek, Nicola Pancotti, Patrick Rebentrost, et al. *Nature*, 2017. `REV`
  [arXiv:1611.09347](https://arxiv.org/abs/1611.09347) · [doi](https://doi.org/10.1038/nature23474) — The review that defined the field's agenda and its caveats.
- **Quantum computing in the NISQ era and beyond** — John Preskill. *Quantum*, 2018. `REV`
  [arXiv:1801.00862](https://arxiv.org/abs/1801.00862) · [doi](https://doi.org/10.22331/q-2018-08-06-79) — Coined "NISQ" and set expectations for noisy devices of 50–100 qubits.
- **Variational quantum algorithms** — M. Cerezo, Andrew Arrasmith, Ryan Babbush, Simon C. Benjamin, et al. *Nature Reviews Physics*, 2021. `REV`
  [arXiv:2012.09265](https://arxiv.org/abs/2012.09265) · [doi](https://doi.org/10.1038/s42254-021-00348-9) — The standard review of hybrid quantum-classical optimization loops.
- **Challenges and opportunities in quantum machine learning** — M. Cerezo, Guillaume Verdon, Hsin-Yuan Huang, Lukasz Cincio, et al. *Nature Computational Science*, 2022. `REV`
  [arXiv:2303.09491](https://arxiv.org/abs/2303.09491) · [doi](https://doi.org/10.1038/s43588-022-00311-3) — A concise statement of where quantum learning might help and what blocks it.
- **Quantum algorithms: A survey of applications and end-to-end complexities** — Alexander M. Dalzell, Sam McArdle, Mario Berta, Przemyslaw Bienias, et al. Cambridge University Press, 2025. `REV`
  [arXiv:2310.03011](https://arxiv.org/abs/2310.03011) · [doi](https://doi.org/10.1017/9781009639651) — Application by application, the full cost of a quantum algorithm including input and output.

### Variational circuits and quantum neural networks

- **Classification with quantum neural networks on near term processors** — Edward Farhi, Hartmut Neven. arXiv, 2018. `NISQ`
  [arXiv:1802.06002](https://arxiv.org/abs/1802.06002) — The readout-qubit circuit classifier that many EO papers, and the example in this repository, are built on.
- **Quantum circuit learning** — Kosuke Mitarai, Makoto Negoro, Masahiro Kitagawa, Keisuke Fujii. *Physical Review A*, 2018. `NISQ`
  [arXiv:1803.00745](https://arxiv.org/abs/1803.00745) · [doi](https://doi.org/10.1103/PhysRevA.98.032309) — Supervised learning with parameterized circuits trained by gradients.
- **Evaluating analytic gradients on quantum hardware** — Maria Schuld, Ville Bergholm, Christian Gogolin, Josh Izaac, et al. *Physical Review A*, 2019. `NISQ`
  [arXiv:1811.11184](https://arxiv.org/abs/1811.11184) · [doi](https://doi.org/10.1103/PhysRevA.99.032331) — The parameter-shift rule, which makes circuit training possible on hardware.
- **Quantum convolutional neural networks** — Iris Cong, Soonwon Choi, Mikhail D. Lukin. *Nature Physics*, 2019. `NISQ`
  [arXiv:1810.03787](https://arxiv.org/abs/1810.03787) · [doi](https://doi.org/10.1038/s41567-019-0648-8) — The convolution-and-pooling circuit design adopted by most image classifiers.
- **Quanvolutional neural networks: Powering image recognition with quantum circuits** — Maxwell Henderson, Samriddhi Shakya, Shashindra Pradhan, Tristan Cook. *Quantum Machine Intelligence*, 2020. `NISQ`
  [arXiv:1904.04767](https://arxiv.org/abs/1904.04767) · [doi](https://doi.org/10.1007/s42484-020-00012-y) — Small random circuits used as image filters in front of a classical network.
- **Transfer learning in hybrid classical-quantum neural networks** — Andrea Mari, Thomas R. Bromley, Josh Izaac, Maria Schuld, et al. *Quantum*, 2020. `NISQ`
  [arXiv:1912.08278](https://arxiv.org/abs/1912.08278) · [doi](https://doi.org/10.22331/q-2020-10-09-340) — A pretrained classical network feeding a small circuit: the template for nearly all hybrid EO classifiers.
- **Data re-uploading for a universal quantum classifier** — Adrián Pérez-Salinas, Alba Cervera-Lierta, Elies Gil-Fuster, José I. Latorre. *Quantum*, 2020. `NISQ`
  [arXiv:1907.02085](https://arxiv.org/abs/1907.02085) · [doi](https://doi.org/10.22331/q-2020-02-06-226) — Repeating the data encoding makes even one qubit a universal classifier.
- **Effect of data encoding on the expressive power of variational quantum-machine-learning models** — Maria Schuld, Ryan Sweke, Johannes Jakob Meyer. *Physical Review A*, 2021. `NISQ`
  [arXiv:2008.08605](https://arxiv.org/abs/2008.08605) · [doi](https://doi.org/10.1103/PhysRevA.103.032430) — A circuit model is a truncated Fourier series whose frequencies are fixed by the encoding.
- **The power of quantum neural networks** — Amira Abbas, David Sutter, Christa Zoufal, Aurelien Lucchi, et al. *Nature Computational Science*, 2021. `NISQ`
  [arXiv:2011.00027](https://arxiv.org/abs/2011.00027) · [doi](https://doi.org/10.1038/s43588-021-00084-1) — Introduces effective dimension as a capacity measure for comparing quantum and classical models.
- **Generalization in quantum machine learning from few training data** — Matthias C. Caro, Hsin-Yuan Huang, M. Cerezo, Kunal Sharma, et al. *Nature Communications*, 2022. `NISQ`
  [arXiv:2111.05292](https://arxiv.org/abs/2111.05292) · [doi](https://doi.org/10.1038/s41467-022-32550-3) — Generalization error grows with the number of trainable gates, not with Hilbert-space dimension.

### Quantum kernels

- **Quantum support vector machine for big data classification** — Patrick Rebentrost, Masoud Mohseni, Seth Lloyd. *Physical Review Letters*, 2014. `FT`
  [arXiv:1307.0471](https://arxiv.org/abs/1307.0471) · [doi](https://doi.org/10.1103/PhysRevLett.113.130503) — The fault-tolerant quantum SVM, with an exponential speedup conditional on quantum access to the data.
- **Supervised learning with quantum-enhanced feature spaces** — Vojtěch Havlíček, Antonio D. Córcoles, Kristan Temme, Aram W. Harrow, et al. *Nature*, 2019. `NISQ` `HW`
  [arXiv:1804.11326](https://arxiv.org/abs/1804.11326) · [doi](https://doi.org/10.1038/s41586-019-0980-2) — Quantum feature maps and kernel estimation on superconducting hardware.
- **Quantum machine learning in feature Hilbert spaces** — Maria Schuld, Nathan Killoran. *Physical Review Letters*, 2019. `NISQ`
  [arXiv:1803.07128](https://arxiv.org/abs/1803.07128) · [doi](https://doi.org/10.1103/PhysRevLett.122.040504) — Data encoding is a feature map, and a quantum model is a kernel method.
- **Supervised quantum machine learning models are kernel methods** — Maria Schuld. arXiv, 2021. `NISQ`
  [arXiv:2101.11020](https://arxiv.org/abs/2101.11020) — Makes the kernel view rigorous for variational models.
- **Power of data in quantum machine learning** — Hsin-Yuan Huang, Michael Broughton, Masoud Mohseni, Ryan Babbush, et al. *Nature Communications*, 2021. `NISQ` `LIMIT`
  [arXiv:2011.01938](https://arxiv.org/abs/2011.01938) · [doi](https://doi.org/10.1038/s41467-021-22539-9) — With enough data, classical models can match quantum ones; gives a test for whether a dataset can show a quantum advantage.
- **A rigorous and robust quantum speed-up in supervised machine learning** — Yunchao Liu, Srinivasan Arunachalam, Kristan Temme. *Nature Physics*, 2021. `FT`
  [arXiv:2010.02174](https://arxiv.org/abs/2010.02174) · [doi](https://doi.org/10.1038/s41567-021-01287-z) — A provable kernel advantage, on a dataset constructed from the discrete logarithm problem.
- **Exponential concentration in quantum kernel methods** — Supanut Thanasilp, Samson Wang, M. Cerezo, Zoë Holmes. *Nature Communications*, 2024. `NISQ` `LIMIT`
  [arXiv:2208.11060](https://arxiv.org/abs/2208.11060) · [doi](https://doi.org/10.1038/s41467-024-49287-w) — Kernel values can concentrate exponentially with qubit number, making them unmeasurable in practice.

### Limits and honest benchmarking

- **Read the fine print** — Scott Aaronson. *Nature Physics*, 2015. `LIMIT`
  [doi](https://doi.org/10.1038/nphys3272) — The four caveats behind every exponential speedup built on quantum linear algebra: state preparation, sparsity, conditioning, and readout.
- **Barren plateaus in quantum neural network training landscapes** — Jarrod R. McClean, Sergio Boixo, Vadim N. Smelyanskiy, Ryan Babbush, et al. *Nature Communications*, 2018. `LIMIT`
  [arXiv:1803.11173](https://arxiv.org/abs/1803.11173) · [doi](https://doi.org/10.1038/s41467-018-07090-4) — Gradients of random parameterized circuits vanish exponentially with qubit number.
- **A quantum-inspired classical algorithm for recommendation systems** — Ewin Tang. *STOC*, 2019. `LIMIT` `QI`
  [arXiv:1807.04271](https://arxiv.org/abs/1807.04271) · [doi](https://doi.org/10.1145/3313276.3316310) — The first dequantization: a classical algorithm matching a celebrated quantum machine-learning speedup.
- **Focus beyond quadratic speedups for error-corrected quantum advantage** — Ryan Babbush, Jarrod R. McClean, Michael Newman, Craig Gidney, et al. *PRX Quantum*, 2021. `LIMIT`
  [arXiv:2011.04149](https://arxiv.org/abs/2011.04149) · [doi](https://doi.org/10.1103/PRXQuantum.2.010103) — Error-correction overhead erases quadratic speedups at realistic problem sizes.
- **Dequantizing algorithms to understand quantum advantage in machine learning** — Ewin Tang. *Nature Reviews Physics*, 2022. `LIMIT` `REV`
  [doi](https://doi.org/10.1038/s42254-022-00511-w) — Short account of which quantum learning speedups survive classical sampling methods.
- **Is quantum advantage the right goal for quantum machine learning?** — Maria Schuld, Nathan Killoran. *PRX Quantum*, 2022. `REV`
  [arXiv:2203.01340](https://arxiv.org/abs/2203.01340) · [doi](https://doi.org/10.1103/PRXQuantum.3.030101) — Argues that beating classical accuracy on small benchmarks is the wrong research question.
- **Disentangling hype from practicality: On realistically achieving quantum advantage** — Torsten Hoefler, Thomas Häner, Matthias Troyer. *Communications of the ACM*, 2023. `LIMIT`
  [arXiv:2307.00523](https://arxiv.org/abs/2307.00523) · [doi](https://doi.org/10.1145/3571725) — Practical advantage needs small data and better-than-quadratic speedups; big-data problems are the hardest case.
- **Better than classical? The subtle art of benchmarking quantum machine learning models** — Joseph Bowles, Shahnawaz Ahmed, Maria Schuld. arXiv, 2024. `LIMIT`
  [arXiv:2403.07059](https://arxiv.org/abs/2403.07059) — Twelve popular quantum models on 160 datasets: out-of-the-box classical models do better, and removing entanglement often changes nothing.
- **Barren plateaus in variational quantum computing** — Martín Larocca, Supanut Thanasilp, Samson Wang, Kunal Sharma, et al. *Nature Reviews Physics*, 2025. `LIMIT` `REV`
  [arXiv:2405.00781](https://arxiv.org/abs/2405.00781) · [doi](https://doi.org/10.1038/s42254-025-00813-9) — The unified account of trainability failures from expressivity, noise, entanglement, and cost-function choice.
- **Does provable absence of barren plateaus imply classical simulability?** — M. Cerezo, Martín Larocca, Diego García-Martín, N. L. Diaz, et al. *Nature Communications*, 2025. `LIMIT`
  [arXiv:2312.09121](https://arxiv.org/abs/2312.09121) · [doi](https://doi.org/10.1038/s41467-025-63099-6) — The circuit families known to be trainable are, for the same structural reason, classically simulable.
- **Quantum convolutional neural networks are effectively classically simulable** — Pablo Bermejo, Paolo Braccia, Manuel S. Rudolph, Zoë Holmes, et al. *PRX Quantum*, 2026. `LIMIT`
  [arXiv:2408.12739](https://arxiv.org/abs/2408.12739) · [doi](https://doi.org/10.1103/8qt9-72ts) — The popular QCNN succeeds on benchmarks that a classical algorithm, given classical shadows of the data, also solves.
- **Exponential quantum advantage in processing massive classical data** — Haimeng Zhao, Alexander Zlokapa, Hartmut Neven, Ryan Babbush, et al. arXiv, 2026. `FT`
  [arXiv:2604.07639](https://arxiv.org/abs/2604.07639) — The counterpoint: a proof that a quantum computer of polylogarithmic size can classify massive classical data processed sample by sample, where a classical machine must be exponentially larger.

### Hardware context

- **Error mitigation for short-depth quantum circuits** — Kristan Temme, Sergey Bravyi, Jay M. Gambetta. *Physical Review Letters*, 2017. `NISQ`
  [arXiv:1612.02058](https://arxiv.org/abs/1612.02058) · [doi](https://doi.org/10.1103/PhysRevLett.119.180509) — Zero-noise extrapolation and probabilistic error cancellation.
- **Evidence for the utility of quantum computing before fault tolerance** — Youngseok Kim, Andrew Eddins, Sajant Anand, Ken Xuan Wei, et al. *Nature*, 2023. `HW`
  [doi](https://doi.org/10.1038/s41586-023-06096-3) — A 127-qubit experiment claimed to exceed brute-force classical simulation.
- **Efficient tensor network simulation of IBM's Eagle kicked Ising experiment** — Joseph Tindall, Matthew Fishman, E. Miles Stoudenmire, Dries Sels. *PRX Quantum*, 2024. `QI` `LIMIT`
  [arXiv:2306.14887](https://arxiv.org/abs/2306.14887) · [doi](https://doi.org/10.1103/PRXQuantum.5.010308) — The same experiment reproduced classically with tensor networks, a pattern worth remembering.
- **Quantum error correction below the surface code threshold** — Google Quantum AI and Collaborators. *Nature*, 2025. `HW`
  [arXiv:2408.13687](https://arxiv.org/abs/2408.13687) · [doi](https://doi.org/10.1038/s41586-024-08449-y) — Logical error rate falls as code distance grows: the experimental basis for fault-tolerant roadmaps.

### Quantum annealing and combinatorial optimization

- **Quantum annealing in the transverse Ising model** — Tadashi Kadowaki, Hidetoshi Nishimori. *Physical Review E*, 1998. `QA`
  [arXiv:cond-mat/9804280](https://arxiv.org/abs/cond-mat/9804280) · [doi](https://doi.org/10.1103/PhysRevE.58.5355) — The origin of quantum annealing.
- **Training a binary classifier with the quantum adiabatic algorithm** — Hartmut Neven, Vasil S. Denchev, Geordie Rose, William G. Macready. arXiv, 2008. `QA`
  [arXiv:0811.0416](https://arxiv.org/abs/0811.0416) — Boosting written as a QUBO, the ancestor of the classifiers used on EO data.
- **Minor-embedding in adiabatic quantum computation: I. The parameter setting problem** — Vicky Choi. *Quantum Information Processing*, 2008. `QA`
  [arXiv:0804.4884](https://arxiv.org/abs/0804.4884) · [doi](https://doi.org/10.1007/s11128-008-0082-9) — Why a problem with N variables needs many more than N physical qubits.
- **Quantum annealing with manufactured spins** — M. W. Johnson, M. H. S. Amin, S. Gildert, T. Lanting, et al. *Nature*, 2011. `QA` `HW`
  [doi](https://doi.org/10.1038/nature10012) — The D-Wave hardware paper.
- **Ising formulations of many NP problems** — Andrew Lucas. *Frontiers in Physics*, 2014. `QA`
  [arXiv:1302.5843](https://arxiv.org/abs/1302.5843) · [doi](https://doi.org/10.3389/fphy.2014.00005) — The cookbook for writing optimization problems as Ising models.
- **A quantum approximate optimization algorithm** — Edward Farhi, Jeffrey Goldstone, Sam Gutmann. arXiv, 2014. `NISQ`
  [arXiv:1411.4028](https://arxiv.org/abs/1411.4028) — QAOA, the gate-model counterpart of annealing.
- **Defining and detecting quantum speedup** — Troels F. Rønnow, Zhihui Wang, Joshua Job, Sergio Boixo, et al. *Science*, 2014. `QA` `LIMIT`
  [arXiv:1401.2910](https://arxiv.org/abs/1401.2910) · [doi](https://doi.org/10.1126/science.1252319) — How to benchmark an annealer fairly, and the first careful test, which found no speedup.
- **Adiabatic quantum computation** — Tameem Albash, Daniel A. Lidar. *Reviews of Modern Physics*, 2018. `QA` `REV`
  [arXiv:1611.04471](https://arxiv.org/abs/1611.04471) · [doi](https://doi.org/10.1103/RevModPhys.90.015002) — The reference review.
- **Support vector machines on the D-Wave quantum annealer** — Dennis Willsch, Madita Willsch, Hans De Raedt, Kristel Michielsen. *Computer Physics Communications*, 2020. `QA` `HW`
  [arXiv:1906.06283](https://arxiv.org/abs/1906.06283) · [doi](https://doi.org/10.1016/j.cpc.2019.107006) — The QUBO formulation of SVM training that the remote-sensing annealing work builds on.
- **Feature selection on quantum computers** — Sascha Mücke, Raoul Heese, Sabine Müller, Moritz Wolter, et al. *Quantum Machine Intelligence*, 2023. `QA` `NISQ`
  [arXiv:2203.13261](https://arxiv.org/abs/2203.13261) · [doi](https://doi.org/10.1007/s42484-023-00099-z) — Feature selection as a QUBO, in general form.
- **Challenges and opportunities in quantum optimization** — Amira Abbas, Andris Ambainis, Brandon Augustino, Andreas Bärtschi, et al. *Nature Reviews Physics*, 2024. `REV`
  [arXiv:2312.02279](https://arxiv.org/abs/2312.02279) · [doi](https://doi.org/10.1038/s42254-024-00770-9) — The current consensus on where quantum optimization could matter and how to benchmark it.

### Tensor networks and quantum-inspired learning

- **Efficient classical simulation of slightly entangled quantum computations** — Guifré Vidal. *Physical Review Letters*, 2003. `QI`
  [arXiv:quant-ph/0301063](https://arxiv.org/abs/quant-ph/0301063) · [doi](https://doi.org/10.1103/PhysRevLett.91.147902) — Circuits with little entanglement are classically simulable: the reason shallow circuits can be dequantized.
- **Tensor decompositions and applications** — Tamara G. Kolda, Brett W. Bader. *SIAM Review*, 2009. `QI` `REV`
  [doi](https://doi.org/10.1137/07070111X) — The standard review of CP and Tucker decompositions.
- **Tensor-train decomposition** — I. V. Oseledets. *SIAM Journal on Scientific Computing*, 2011. `QI`
  [doi](https://doi.org/10.1137/090752286) — The tensor-train format, known in physics as the matrix product state.
- **O(d log N)-quantics approximation of N-d tensors in high-dimensional numerical modeling** — Boris N. Khoromskij. *Constructive Approximation*, 2011. `QI`
  [doi](https://doi.org/10.1007/s00365-011-9131-1) — Quantized tensor trains: the encoding of grid functions that tensor-network flow solvers rely on.
- **The density-matrix renormalization group in the age of matrix product states** — Ulrich Schollwöck. *Annals of Physics*, 2011. `QI` `REV`
  [arXiv:1008.3477](https://arxiv.org/abs/1008.3477) · [doi](https://doi.org/10.1016/j.aop.2010.09.012) — The reference for matrix-product-state algorithms.
- **A practical introduction to tensor networks: Matrix product states and projected entangled pair states** — Román Orús. *Annals of Physics*, 2014. `QI` `REV`
  [arXiv:1306.2164](https://arxiv.org/abs/1306.2164) · [doi](https://doi.org/10.1016/j.aop.2014.06.013) — The most accessible introduction.
- **Tensorizing neural networks** — Alexander Novikov, Dmitry Podoprikhin, Anton Osokin, Dmitry Vetrov. *NeurIPS*, 2015. `QI`
  [arXiv:1509.06569](https://arxiv.org/abs/1509.06569) — Stores neural-network weight matrices as tensor trains; the idea behind the classifier in this repository.
- **Supervised learning with tensor networks** — E. Miles Stoudenmire, David J. Schwab. *NeurIPS*, 2016. `QI`
  [arXiv:1605.05775](https://arxiv.org/abs/1605.05775) — Matrix product states as image classifiers. Preprint title: "Supervised learning with quantum-inspired tensor networks".
- **Towards quantum machine learning with tensor networks** — William Huggins, Piyush Patil, Bradley Mitchell, K. Birgitta Whaley, et al. *Quantum Science and Technology*, 2019. `QI` `NISQ`
  [arXiv:1803.11537](https://arxiv.org/abs/1803.11537) · [doi](https://doi.org/10.1088/2058-9565/aaea94) — Tensor-network classifiers that can be trained classically and deployed as quantum circuits.
- **Tensor networks for quantum machine learning** — Hans-Martin Rieser, Frank Köster, Arne Peter Raulf. *Proceedings of the Royal Society A*, 2023. `QI` `REV`
  [arXiv:2303.11735](https://arxiv.org/abs/2303.11735) · [doi](https://doi.org/10.1098/rspa.2023.0218) — Review connecting the two fields.

### Data loading and image encoding

- **Transformation of quantum states using uniformly controlled rotations** — Mikko Möttönen, Juha J. Vartiainen, Ville Bergholm, Martti M. Salomaa. *Quantum Information and Computation*, 2005. `FT`
  [arXiv:quant-ph/0407010](https://arxiv.org/abs/quant-ph/0407010) · [doi](https://doi.org/10.26421/QIC5.6-5) — The standard circuit for amplitude encoding.
- **Quantum random access memory** — Vittorio Giovannetti, Seth Lloyd, Lorenzo Maccone. *Physical Review Letters*, 2008. `FT`
  [arXiv:0708.1879](https://arxiv.org/abs/0708.1879) · [doi](https://doi.org/10.1103/PhysRevLett.100.160501) — The memory device that fault-tolerant quantum learning speedups assume.
- **A flexible representation of quantum images for polynomial preparation, image compression, and processing operations** — Phuc Q. Le, Fangyan Dong, Kaoru Hirota. *Quantum Information Processing*, 2011. `FT`
  [doi](https://doi.org/10.1007/s11128-010-0177-y) — FRQI, the first widely used quantum image representation.
- **Quantum-state preparation with universal gate decompositions** — Martin Plesch, Časlav Brukner. *Physical Review A*, 2011. `FT` `LIMIT`
  [arXiv:1003.5760](https://arxiv.org/abs/1003.5760) · [doi](https://doi.org/10.1103/PhysRevA.83.032302) — Preparing a general n-qubit state costs a number of gates exponential in n.
- **NEQR: A novel enhanced quantum representation of digital images** — Yi Zhang, Kai Lu, Yinghui Gao, Mo Wang. *Quantum Information Processing*, 2013. `FT`
  [doi](https://doi.org/10.1007/s11128-013-0567-z) — Stores pixel values in basis states rather than amplitudes.
- **Robust data encodings for quantum classifiers** — Ryan LaRose, Brian Coyle. *Physical Review A*, 2020. `NISQ`
  [arXiv:2003.01695](https://arxiv.org/abs/2003.01695) · [doi](https://doi.org/10.1103/PhysRevA.102.032420) — The encoding determines both what a classifier can learn and how it degrades under noise.
- **QRAM: A survey and critique** — Samuel Jaques, Arthur G. Rattew. *Quantum*, 2025. `LIMIT` `REV`
  [arXiv:2305.10310](https://arxiv.org/abs/2305.10310) · [doi](https://doi.org/10.22331/q-2025-12-02-1922) — Why a large, cheap quantum memory is unlikely, and what that means for big-data algorithms.

## Part II: Earth observation and remote sensing

Satellite archives are large, classical, and high-dimensional. Every method
below therefore starts with the same step: compress an image to the handful of
features that fit on today's qubits. How that compression is done, and how much
of the result it explains, is the thread running through this part.

### Reviews, perspectives, and agency studies

- **A near-term quantum computing approach for hard computational problems in space exploration** — Vadim N. Smelyanskiy, Eleanor G. Rieffel, Sergey I. Knysh, Colin P. Williams, et al. arXiv (NASA Ames), 2012. `REV` `QA`
  [arXiv:1204.2821](https://arxiv.org/abs/1204.2821) — NASA's early mapping of space problems, including remote-sensing data fusion and mission planning, onto Ising models for quantum annealing.
- **Advantages and bottlenecks of quantum machine learning for remote sensing** — Daniela A. Zaidenberg, Alessandro Sebastianelli, Dario Spiller, Bertrand Le Saux, et al. *IGARSS*, 2021. `REV` `NISQ`
  [arXiv:2101.10657](https://arxiv.org/abs/2101.10657) · [doi](https://doi.org/10.1109/IGARSS47720.2021.9553133) — The concept paper that opened the gate-based line, with first quantum neural network experiments on EuroSAT.
- **Quantum Computing for Earth Observation (QC4EO) study** — Forschungszentrum Jülich, IQM, INFN, Thales Alenia Space. ESA study reports, 2023. `REV`
  [ESA project page and reports](https://eo4society.esa.int/projects/qc4eo-study/) — Screens twelve EO use cases and analyzes four in depth (mission planning, multiple-view geometry, optical data analysis, SAR raw-data processing), with a 15-year hardware outlook.
- **Quantum Advantage for Earth Observation (QA4EO) study** — Soronzonbold Otgonbaatar, Olli Nurmi, Mikael Johansson, Jarmo Mäkelä, et al. ESA study report (DLR, VTT, CSC, and partners), 2023. `REV`
  [ESA project page](https://eo4society.esa.int/projects/qa4eo-study/) · [final report (PDF)](https://eo4society.esa.int/wp-content/uploads/2024/01/QA4EO_Study_final_report.pdf) — Identifies four hard EO use cases: variational image processing, a climate-adaptation digital twin on HPC plus quantum, hyperspectral feature selection, and uncertainty quantification.
- **Exploiting the quantum advantage for satellite image processing: Review and assessment** — Soronzonbold Otgonbaatar, Dieter Kranzlmüller. *IEEE Transactions on Quantum Engineering*, 2024. `REV`
  [arXiv:2308.09453](https://arxiv.org/abs/2308.09453) · [doi](https://doi.org/10.1109/TQE.2023.3338970) — Reviews the field and adds Clifford+T resource estimates for parameterized circuits, concluding that quantum models offer an advantage only if they generalize better than classical ones.
- **Quantum machine learning for large-scale classical datasets with applications in Earth observation** — Soronzonbold Otgonbaatar. PhD dissertation, LMU München, 2025. `REV`
  [doi](https://doi.org/10.5282/edoc.35211) — One consolidated reference for the annealing and gate-based supervised-learning approaches to EO data.
- **Quantum computing for space applications: A selective review and perspectives** — Pietro Torta, Rebecca Casati, Stefano Bruni, Antonio Mandarino, et al. *EPJ Quantum Technology*, 2025. `REV`
  [doi](https://doi.org/10.1140/epjqt/s40507-025-00369-8) — Places EO image classification and satellite scheduling within the wider space-sector use of quantum computing.
- **Quo vadis, quantum machine learning?: Quantum kernel methods meet Earth observation** — Artur Miroszewski, Jakub Nalepa, Agata M. Wijata, Jakub Mielczarek, et al. *IEEE Geoscience and Remote Sensing Magazine*, 2026. `REV`
  [doi](https://doi.org/10.1109/MGRS.2025.3596291) — Magazine-length treatment of quantum kernel methods on EO data.
- **Quantum machine learning for Earth observation: A review and future prospects** — Alessandro Sebastianelli, Francesco Mauro, Amer Delilbasic, Pietro Di Stasio, et al. *IEEE Geoscience and Remote Sensing Magazine*, 2026. `REV`
  [doi](https://doi.org/10.1109/MGRS.2026.3676829) — The current community-wide systematic review, written across the main European groups.

### Quantum annealing

- **Deploying a quantum annealing processor to detect tree cover in aerial imagery of California** — Edward Boyda, Saikat Basu, Sangram Ganguly, Andrew Michaelis, et al. *PLOS ONE*, 2017. `QA` `HW`
  [doi](https://doi.org/10.1371/journal.pone.0172505) — The earliest hardware study on real remote-sensing imagery in this list; it reports no advantage over simulated annealing.
- **Approaching remote sensing image classification with ensembles of support vector machines on the D-Wave quantum annealer** — Gabriele Cavallaro, Dennis Willsch, Madita Willsch, Kristel Michielsen, et al. *IGARSS*, 2020. `QA` `HW`
  [doi](https://doi.org/10.1109/IGARSS39084.2020.9323544) — Brought annealer-trained SVM ensembles to multispectral image classification.
- **A quantum annealer for subset feature selection and the classification of hyperspectral images** — Soronzonbold Otgonbaatar, Mihai Datcu. *IEEE JSTARS*, 2021. `QA` `HW`
  [doi](https://doi.org/10.1109/JSTARS.2021.3095377) — Poses mutual-information band selection and boosted classifiers as QUBOs on a D-Wave annealer; the reference for annealing-based hyperspectral band selection.
- **Assembly of a coreset of Earth observation images on a small quantum computer** — Soronzonbold Otgonbaatar, Mihai Datcu. *Electronics*, 2021. `QA` `HW`
  [doi](https://doi.org/10.3390/electronics10202482) — Introduces coresets, small weighted subsets of a large dataset, so that EO training problems fit on an annealer.
- **Quantum support vector regression for biophysical variable estimation in remote sensing** — Edoardo Pasetto, Amer Delilbasic, Gabriele Cavallaro, Madita Willsch, et al. *IGARSS*, 2022. `QA` `HW`
  [doi](https://doi.org/10.1109/IGARSS46834.2022.9883963) — Extends annealing from classification to regression by writing support vector regression as a QUBO.
- **A single-step multiclass SVM based on quantum annealing for remote sensing data classification** — Amer Delilbasic, Bertrand Le Saux, Morris Riedel, Kristel Michielsen, et al. *IEEE JSTARS*, 2024. `QA` `HW`
  [arXiv:2303.11705](https://arxiv.org/abs/2303.11705) · [doi](https://doi.org/10.1109/JSTARS.2023.3336926) — Poses direct multiclass SVM training as one QUBO instead of many binary problems.
- **Quantum annealing for linear spectral unmixing: A proof-of-concept** — Mats Riet, Robert Wezeman, Tariq Bontekoe, Frank Phillipson, et al. *International Journal of Remote Sensing*, 2025. `QA`
  [doi](https://doi.org/10.1080/01431161.2025.2557584) — A QUBO formulation of linear spectral unmixing, presented by its authors as the first.

### Gate-based learning on optical imagery

- **Multi-spectral image classification with quantum neural network** — Piotr Gawron, Stanisław Lewiński. *IGARSS*, 2020. `NISQ`
  [doi](https://doi.org/10.1109/IGARSS39084.2020.9323065) — One of the first circuit-based quantum classifiers for multispectral land-cover data.
- **Methods for accelerating geospatial data processing using quantum computers** — Max Henderson, Jarred Gallina, Michael Brett. *Quantum Machine Intelligence*, 2021. `NISQ` `HW`
  [arXiv:2004.03079](https://arxiv.org/abs/2004.03079) · [doi](https://doi.org/10.1007/s42484-020-00034-6) — A quanvolutional network for satellite images run on a Rigetti processor; it matches, and does not beat, the classical network.
- **Classification of remote sensing images with parameterized quantum gates** — Soronzonbold Otgonbaatar, Mihai Datcu. *IEEE Geoscience and Remote Sensing Letters*, 2022. `NISQ`
  [doi](https://doi.org/10.1109/LGRS.2021.3108014) — An early parameterized-circuit classifier for EuroSAT: a classical network compresses each image to a few bits, which a 17-qubit circuit classifies.
- **On circuit-based hybrid quantum neural networks for remote sensing imagery classification** — Alessandro Sebastianelli, Daniela A. Zaidenberg, Dario Spiller, Bertrand Le Saux, et al. *IEEE JSTARS*, 2022. `NISQ`
  [arXiv:2109.09484](https://arxiv.org/abs/2109.09484) · [doi](https://doi.org/10.1109/JSTARS.2021.3134785) — The most-cited paper in the field: a quantum layer inside a CNN for multiclass EuroSAT, with entangling circuits scoring best.
- **Quantum transfer learning for real-world, small, and high-dimensional remotely sensed datasets** — Soronzonbold Otgonbaatar, Gottfried Schwarz, Mihai Datcu, Dieter Kranzlmüller. *IEEE JSTARS*, 2023. `NISQ`
  [arXiv:2209.07799](https://arxiv.org/abs/2209.07799) · [doi](https://doi.org/10.1109/JSTARS.2023.3316306) — Couples a pretrained VGG16 with multi-qubit layers and uses effective dimension to compare circuit designs on easy and hard EO datasets.
- **HyperQUEEN: Hyperspectral quantum deep network for image restoration** — Chia-Hsiang Lin, You-Yao Chen. *IEEE Transactions on Geoscience and Remote Sensing*, 2023. `NISQ`
  [doi](https://doi.org/10.1109/TGRS.2023.3274355) — Moves quantum EO beyond classification, to restoration of damaged hyperspectral images.
- **Latent style-based quantum GAN for high-quality image generation** — Su Yeon Chang, Supanut Thanasilp, Bertrand Le Saux, Sofia Vallecorsa, et al. arXiv, 2024. `NISQ`
  [arXiv:2406.02668](https://arxiv.org/abs/2406.02668) — A generative model for satellite imagery: a ten-qubit quantum GAN working in the latent space of a classical autoencoder.
- **Breaking concentration barriers for quantum extreme learning on digital quantum processors** — Timothée Dao, Ege Yilmaz, Ibrahim Shehzad, Christophe Pere, et al. arXiv, 2026. `NISQ` `HW`
  [arXiv:2603.13005](https://arxiv.org/abs/2603.13005) — The largest hardware learning experiment to include satellite image classification, on IBM processors with up to 124 qubits.

### Quantum kernels

- **Quantum support vector machine algorithms for remote sensing data classification** — Amer Delilbasic, Gabriele Cavallaro, Madita Willsch, Farid Melgani, et al. *IGARSS*, 2021. `QA` `NISQ`
  [doi](https://doi.org/10.1109/IGARSS47720.2021.9554802) — Sets out both the annealing and the circuit formulation of the quantum SVM for remote sensing.
- **Detecting clouds in multispectral satellite images using quantum-kernel support vector machines** — Artur Miroszewski, Jakub Mielczarek, Grzegorz Czelusta, Filip Szczepanek, et al. *IEEE JSTARS*, 2023. `NISQ`
  [arXiv:2302.08270](https://arxiv.org/abs/2302.08270) · [doi](https://doi.org/10.1109/JSTARS.2023.3304122) — The reference quantum-kernel study on a real Landsat-8 benchmark: accuracy on par with RBF kernels, and kernels without entanglement do equally well.
- **Large-scale quantum kernels for hyperspectral data classification** — Amer Delilbasic, Artur Miroszewski, Agata M. Wijata, Jakub Nalepa, et al. *IEEE JSTARS*, 2026. `NISQ` `QI`
  [arXiv:2605.17587](https://arxiv.org/abs/2605.17587) · [doi](https://doi.org/10.1109/JSTARS.2026.3727251) — Quantum-kernel SVMs on hundreds of spectral bands without heavy dimensionality reduction, made possible by tensor-network simulation.

### SAR and InSAR

- **Quantum annealing approach: Feature extraction and segmentation of synthetic aperture radar image** — Soronzonbold Otgonbaatar, Mihai Datcu. *IGARSS*, 2020. `QA`
  [doi](https://doi.org/10.1109/IGARSS39084.2020.9323504) — Writes a Markov random field in Ising form to segment SAR imagery on an annealer.
- **Quantum annealing approaches to the phase-unwrapping problem in synthetic-aperture radar imaging** — Khaled A. Helal Kelany, Nikitas Dimopoulos, Clemens P. J. Adolphs, Bardia Barabadi, et al. *IEEE Quantum Week (QCE)*, 2020. `QA` `HW`
  [arXiv:2010.00220](https://arxiv.org/abs/2010.00220) · [doi](https://doi.org/10.1109/QCE49297.2020.00025) — QUBO formulation of phase unwrapping, with interferograms split into annealer-sized pieces.
- **Quantum annealer for network flow minimization in InSAR images** — Soronzonbold Otgonbaatar, Mihai Datcu. *EUSAR*, 2021. `QA`
  [DLR elib](https://elib.dlr.de/141644/) — Formulates the residue network-flow step of phase unwrapping for an annealer.
- **Natural embedding of the Stokes parameters of polarimetric synthetic aperture radar images in a gate-based quantum computer** — Soronzonbold Otgonbaatar, Mihai Datcu. *IEEE Transactions on Geoscience and Remote Sensing*, 2022. `NISQ` `HW`
  [doi](https://doi.org/10.1109/TGRS.2021.3110056) — A physics-motivated encoding: polarization states of PolSAR pixels map directly onto qubit states, tested on an IBM device.
- **A quantum range-Doppler algorithm for synthetic aperture radar image formation** — Alessandro Giovagnoli, Sigurd Huber, Gerhard Krieger. arXiv, 2025. `FT`
  [arXiv:2504.20811](https://arxiv.org/abs/2504.20811) — A non-learning line: SAR raw-data focusing as a quantum circuit built on the quantum Fourier transform.
- **SAR and InSAR change detection with quantum generative models** — Samwel K. Sekwao, Shaunak De, Alexis Hocken, Scott Staniewicz, et al. arXiv, 2026. `NISQ` `HW`
  [arXiv:2609.05313](https://arxiv.org/abs/2609.05313) — Trains and runs a quantum generative model on trapped-ion hardware against commercial SAR acquisitions.

### Mission planning and satellite operations

- **Heterogeneous quantum computing for satellite constellation optimization: Solving the weighted k-clique problem** — Gideon Bass, Casey Tomlin, Vaibhaw Kumar, Pete Rihaczek, et al. *Quantum Science and Technology*, 2018. `QA` `HW`
  [arXiv:1709.05381](https://arxiv.org/abs/1709.05381) · [doi](https://doi.org/10.1088/2058-9565/aaadc2) — Early annealer-plus-classical pipeline for choosing satellite sub-constellations that maximize coverage.
- **Agile Earth observation satellite scheduling with a quantum annealer** — Tobias Stollenwerk, Vincent Michaud, Elisabeth Lobe, Mathieu Picard, et al. *IEEE Transactions on Aerospace and Electronic Systems*, 2021. `QA` `HW`
  [arXiv:2006.09724](https://arxiv.org/abs/2006.09724) · [doi](https://doi.org/10.1109/TAES.2021.3088490) — The DLR and Airbus benchmark of a real annealer on acquisition scheduling; solution quality falls quickly with instance size. Preprint title: "Image acquisition planning for Earth observation satellites with a quantum annealer".
- **Quantum algorithms applied to satellite mission planning for Earth observation** — Serge Rainjonneau, Igor Tokarev, Sergei Iudin, Saaketh Rayaprolu, et al. *IEEE JSTARS*, 2023. `NISQ` `QA`
  [arXiv:2302.07181](https://arxiv.org/abs/2302.07181) · [doi](https://doi.org/10.1109/JSTARS.2023.3287154) — An industry study on real request sets using hybrid quantum reinforcement learning and optimization.
- **A hybrid classical quantum computing approach to the satellite mission planning problem** — Nils Quetschlich, Vincent Koch, Lukas Burgholzer, Robert Wille. *IEEE Quantum Week (QCE)*, 2023. `NISQ`
  [arXiv:2308.00029](https://arxiv.org/abs/2308.00029) · [doi](https://doi.org/10.1109/QCE57702.2023.00079) — Open-source gate-based formulation (VQE, QAOA) of mission planning.
- **Quantum optimization methods for satellite mission planning** — Antón Makarov, Carlos Pérez-Herradón, Giacomo Franceschetto, Márcio M. Taddei, et al. *IEEE Access*, 2024. `QA` `NISQ` `HW`
  [arXiv:2404.05516](https://arxiv.org/abs/2404.05516) · [doi](https://doi.org/10.1109/ACCESS.2024.3402990) — Measures what current annealers and QAOA can solve on the SPOT5 benchmark: tens of requests, not thousands.

### Quantum-inspired methods on EO data

- **Quantum-inspired tensor network for Earth science** — Soronzonbold Otgonbaatar, Dieter Kranzlmüller. *IGARSS*, 2023. `QI`
  [arXiv:2301.07528](https://arxiv.org/abs/2301.07528) · [doi](https://doi.org/10.1109/IGARSS52108.2023.10282577) — Tensor networks compress physics-informed neural networks and hyperspectral data on classical hardware.

## Part III: Climate and weather modeling

A weather or climate model is a nonlinear, dissipative, chaotic PDE system with
~10⁹ degrees of freedom, initialised from observations and read out as full
fields. Each of those properties collides with a known limit of quantum
algorithms, so this part lists the limits next to the algorithms.

### Perspectives and roadmaps

- **Can a quantum computer be applied for numerical weather prediction?** — A. V. Frolov. *Russian Meteorology and Hydrology*, 2017. `REV`
  [doi](https://doi.org/10.3103/S1068373917090011) — An early paper posing the question from inside a national weather service.
- **Quantum technologies for climate change: Preliminary assessment** — Casey Berger, Agustin Di Paolo, Tracey Forrest, Stuart Hadfield, et al. arXiv, 2021. `REV`
  [arXiv:2107.05362](https://arxiv.org/abs/2107.05362) — First cross-sector assessment of where quantum computing, sensing, and simulation could plausibly affect climate modeling and mitigation.
- **Quantum computers for weather and climate prediction: The good, the bad, and the noisy** — Felix Tennie, Tim Palmer. *Bulletin of the American Meteorological Society*, 2023. `REV`
  [arXiv:2210.17460](https://arxiv.org/abs/2210.17460) · [doi](https://doi.org/10.1175/BAMS-D-22-0031.1) — The standard introduction for meteorologists: tests a nonlinear quantum ODE algorithm on a simple model and names data input/output as the central obstacle.
- **Quantum computing for climate change detection, climate modeling, and climate digital twin** — Soronzonbold Otgonbaatar, Olli Nurmi, Mikael Johansson, Jarmo Mäkelä, et al. TechRxiv / DLR report, 2023. `REV`
  [doi](https://doi.org/10.36227/techrxiv.24478663.v1) · [DLR elib](https://elib.dlr.de/198760/) — Maps quantum use cases onto a climate digital twin and compares time and energy to solution against classical HPC.
- **Opportunities and challenges of quantum computing for climate modelling** — Mierk Schwabe, Lorenzo Pastori, Inés de Vega, Pierre Gentine, et al. *Environmental Data Science*, 2025. `REV`
  [arXiv:2502.10488](https://arxiv.org/abs/2502.10488) · [doi](https://doi.org/10.1017/eds.2025.10010) — Position paper from climate modelers covering quantum PDE solvers, learned parameterizations, and optimization for model tuning.
- **Quantum computing for nonlinear differential equations and turbulence** — Felix Tennie, Sylvain Laizet, Seth Lloyd, Luca Magri. *Nature Reviews Physics*, 2025. `REV`
  [arXiv:2406.04826](https://arxiv.org/abs/2406.04826) · [doi](https://doi.org/10.1038/s42254-024-00799-w) — Reviews quantum algorithms for nonlinear equations and matches algorithm classes to hardware classes for turbulence.

### Linear systems and differential equations

The fault-tolerant toolbox that every "quantum dynamical core" proposal rests on.

- **Quantum algorithm for linear systems of equations** — Aram W. Harrow, Avinatan Hassidim, Seth Lloyd. *Physical Review Letters*, 2009. `FT`
  [arXiv:0811.3171](https://arxiv.org/abs/0811.3171) · [doi](https://doi.org/10.1103/PhysRevLett.103.150502) — HHL: prepares a state proportional to A⁻¹b in time polylogarithmic in dimension, given sparsity, good conditioning, and efficient state preparation.
- **Quantum algorithm for systems of linear equations with exponentially improved dependence on precision** — Andrew M. Childs, Robin Kothari, Rolando D. Somma. *SIAM Journal on Computing*, 2017. `FT`
  [arXiv:1511.02306](https://arxiv.org/abs/1511.02306) · [doi](https://doi.org/10.1137/16M1087072) — Cut the precision dependence of quantum linear solvers from poly(1/ε) to polylog(1/ε).
- **High-order quantum algorithm for solving linear differential equations** — Dominic W. Berry. *Journal of Physics A*, 2014. `FT`
  [arXiv:1010.2745](https://arxiv.org/abs/1010.2745) · [doi](https://doi.org/10.1088/1751-8113/47/10/105301) — First efficient quantum algorithm for sparse linear ODE systems, encoding a time integrator into one linear system.
- **Quantum algorithm for linear differential equations with exponentially improved dependence on precision** — Dominic W. Berry, Andrew M. Childs, Aaron Ostrander, Guoming Wang. *Communications in Mathematical Physics*, 2017. `FT`
  [arXiv:1701.03684](https://arxiv.org/abs/1701.03684) · [doi](https://doi.org/10.1007/s00220-017-3002-y) — The Taylor-series ODE solver used as a subroutine by most later nonlinear algorithms.
- **Quantum singular value transformation and beyond: Exponential improvements for quantum matrix arithmetics** — András Gilyén, Yuan Su, Guang Hao Low, Nathan Wiebe. *STOC*, 2019. `FT`
  [arXiv:1806.01838](https://arxiv.org/abs/1806.01838) · [doi](https://doi.org/10.1145/3313276.3316366) — The framework that unifies linear solvers, Hamiltonian simulation, and amplitude amplification.
- **Quantum algorithms and the finite element method** — Ashley Montanaro, Sam Pallister. *Physical Review A*, 2016. `FT` `LIMIT`
  [arXiv:1512.05903](https://arxiv.org/abs/1512.05903) · [doi](https://doi.org/10.1103/PhysRevA.93.032324) — Counting every step end to end, the speedup for finite-element PDE solving is only polynomial in fixed spatial dimension.
- **High-precision quantum algorithms for partial differential equations** — Andrew M. Childs, Jin-Peng Liu, Aaron Ostrander. *Quantum*, 2021. `FT`
  [arXiv:2002.07868](https://arxiv.org/abs/2002.07868) · [doi](https://doi.org/10.22331/q-2021-11-10-574) — Finite-difference and spectral quantum PDE solvers with polylogarithmic precision dependence.
- **Quantum vs. classical algorithms for solving the heat equation** — Noah Linden, Ashley Montanaro, Changpeng Shao. *Communications in Mathematical Physics*, 2022. `FT` `LIMIT`
  [arXiv:2004.06516](https://arxiv.org/abs/2004.06516) · [doi](https://doi.org/10.1007/s00220-022-04442-6) — A like-for-like comparison of ten methods finds at most a quadratic quantum speedup, and none from the linear-systems route.
- **Linear combination of Hamiltonian simulation for nonunitary dynamics with optimal state preparation cost** — Dong An, Jin-Peng Liu, Lin Lin. *Physical Review Letters*, 2023. `FT`
  [arXiv:2303.01029](https://arxiv.org/abs/2303.01029) · [doi](https://doi.org/10.1103/PhysRevLett.131.150603) — Solves dissipative linear dynamics without a linear-system solve.
- **Quantum simulation of partial differential equations via Schrödingerization** — Shi Jin, Nana Liu, Yue Yu. *Physical Review Letters*, 2024. `FT`
  [arXiv:2212.13969](https://arxiv.org/abs/2212.13969) · [doi](https://doi.org/10.1103/PhysRevLett.133.230602) — Maps general linear non-unitary PDEs to Schrödinger-type equations in one extra dimension, so Hamiltonian simulation applies.
- **Exponential quantum speedup in simulating coupled classical oscillators** — Ryan Babbush, Dominic W. Berry, Robin Kothari, Rolando D. Somma, et al. *Physical Review X*, 2023. `FT`
  [arXiv:2303.13012](https://arxiv.org/abs/2303.13012) · [doi](https://doi.org/10.1103/PhysRevX.13.041041) — A proven exponential speedup for a classical wave-type system, under the conditions that matter: rule-generated inputs and a global observable as output.
- **Quantum differential equation solvers: Limitations and fast-forwarding** — Dong An, Jin-Peng Liu, Daochen Wang, Qi Zhao. *Communications in Mathematical Physics*, 2025. `FT` `LIMIT`
  [arXiv:2211.05246](https://arxiv.org/abs/2211.05246) · [doi](https://doi.org/10.1007/s00220-025-05358-7) — Lower bounds for non-normal or growing linear dynamics, and the structured classes that escape them.

### Nonlinearity and chaos

- **A quantum algorithm to solve nonlinear differential equations** — Sarah K. Leyton, Tobias J. Osborne. arXiv, 2008. `FT`
  [arXiv:0812.4423](https://arxiv.org/abs/0812.4423) — First quantum algorithm for nonlinear ODEs; its cost grows exponentially with integration time.
- **Koopman–von Neumann approach to quantum simulation of nonlinear classical dynamics** — Ilon Joseph. *Physical Review Research*, 2020. `FT`
  [arXiv:2003.09980](https://arxiv.org/abs/2003.09980) · [doi](https://doi.org/10.1103/PhysRevResearch.2.043102) — Embeds nonlinear classical dynamics as linear unitary evolution of a phase-space amplitude.
- **Quantum algorithm for nonlinear differential equations** — Seth Lloyd, Giacomo De Palma, Can Gokler, Bobak Kiani, et al. arXiv, 2020. `FT`
  [arXiv:2011.06571](https://arxiv.org/abs/2011.06571) — The many-copies nonlinear algorithm that Tennie and Palmer test on a weather-like model.
- **Efficient quantum algorithm for dissipative nonlinear differential equations** — Jin-Peng Liu, Herman Øie Kolden, Hari K. Krovi, Nuno F. Loureiro, et al. *PNAS*, 2021. `FT` `LIMIT`
  [arXiv:2011.03185](https://arxiv.org/abs/2011.03185) · [doi](https://doi.org/10.1073/pnas.2026805118) — Carleman linearization is efficient when dissipation dominates nonlinearity (R < 1) and provably intractable in the worst case for R ≥ √2.
- **Limitations for quantum algorithms to solve turbulent and chaotic systems** — Dylan Lewis, Stephan Eidenbenz, Balasubramanya Nadiga, Yiğit Subaşı. *Quantum*, 2024. `FT` `LIMIT`
  [arXiv:2307.09593](https://arxiv.org/abs/2307.09593) · [doi](https://doi.org/10.22331/q-2024-10-24-1509) — For any system with a positive Lyapunov exponent, producing the solution state costs at least exponentially in integration time.
- **Quantum lower bounds for simulating fluid dynamics** — Abtin Ameri, Joseph Carolan, Andrew M. Childs, Hari Krovi. arXiv, 2026. `FT` `LIMIT`
  [arXiv:2603.12161](https://arxiv.org/abs/2603.12161) — Worst-case lower bounds on the number of initial-state copies for the KdV and incompressible Euler equations.

### Quantum computational fluid dynamics

- **Quantum lattice-gas model for computational fluid dynamics** — Jeffrey Yepez. *Physical Review E*, 2001. `FT`
  [doi](https://doi.org/10.1103/PhysRevE.63.046702) — The first use of quantum-computing ideas for fluid simulation and the ancestor of quantum lattice-Boltzmann methods.
- **Finding flows of a Navier–Stokes fluid through quantum computing** — Frank Gaitan. *npj Quantum Information*, 2020. `FT`
  [doi](https://doi.org/10.1038/s41534-020-00291-0) — A quantum algorithm for the Navier–Stokes equations, validated in simulation on nozzle flow with a shock.
- **Variational quantum algorithms for nonlinear problems** — Michael Lubasch, Jaewoo Joo, Pierre Moinier, Martin Kiffner, et al. *Physical Review A*, 2020. `NISQ` `HW`
  [arXiv:1907.09032](https://arxiv.org/abs/1907.09032) · [doi](https://doi.org/10.1103/PhysRevA.101.010301) — Introduced the multi-copy variational treatment of nonlinear PDE terms, with a proof of principle on an IBM device.
- **Quantum algorithm for the collisionless Boltzmann equation** — Blaga N. Todorova, René Steijl. *Journal of Computational Physics*, 2020. `FT`
  [doi](https://doi.org/10.1016/j.jcp.2020.109347) — First quantum Boltzmann method, with circuit primitives for streaming and reflection.
- **Solving nonlinear differential equations with differentiable quantum circuits** — Oleksandr Kyriienko, Annie E. Paine, Vincent E. Elfving. *Physical Review A*, 2021. `NISQ`
  [arXiv:2011.10395](https://arxiv.org/abs/2011.10395) · [doi](https://doi.org/10.1103/PhysRevA.103.052416) — The quantum analogue of physics-informed neural networks, later applied to an atmospheric model equation.
- **Quantum algorithm for the advection–diffusion equation simulated with the lattice Boltzmann method** — Ljubomir Budinski. *Quantum Information Processing*, 2021. `FT`
  [doi](https://doi.org/10.1007/s11128-021-02996-3) — First gate-level quantum lattice-Boltzmann circuit for advection–diffusion.
- **Analysis of Carleman linearization of lattice Boltzmann** — Wael Itani, Sauro Succi. *Fluids*, 2022. `FT`
  [arXiv:2111.11327](https://arxiv.org/abs/2111.11327) · [doi](https://doi.org/10.3390/fluids7010024) — Origin of the Carleman-linearized lattice-Boltzmann route to nonlinear quantum CFD.
- **Variational quantum solutions to the advection–diffusion equation for applications in fluid dynamics** — Reuben Demirdjian, Daniel Gunlycke, Carolyn A. Reynolds, James D. Doyle, et al. *Quantum Information Processing*, 2022. `NISQ` `HW`
  [arXiv:2208.11780](https://arxiv.org/abs/2208.11780) · [doi](https://doi.org/10.1007/s11128-022-03667-7) — A numerical-weather-prediction group solves a small advection–diffusion problem on IBM hardware, framed as a step toward forecasting.
- **Variational quantum algorithms for computational fluid dynamics** — Dieter Jaksch, Peyman Givi, Andrew J. Daley, Thomas Rung. *AIAA Journal*, 2023. `NISQ`
  [arXiv:2209.04915](https://arxiv.org/abs/2209.04915) · [doi](https://doi.org/10.2514/1.J062426) — The reference perspective on variational CFD.
- **Hybrid quantum algorithms for flow problems** — Sachin S. Bharadwaj, Katepalli R. Sreenivasan. *PNAS*, 2023. `FT`
  [arXiv:2307.00391](https://arxiv.org/abs/2307.00391) · [doi](https://doi.org/10.1073/pnas.2311014120) — A gate-level end-to-end flow solver that includes the cost of extracting an observable.
- **Quantum computing for fluids: Where do we stand?** — Sauro Succi, Wael Itani, Katepalli Sreenivasan, René Steijl. *EPL*, 2023. `REV`
  [arXiv:2307.05157](https://arxiv.org/abs/2307.05157) · [doi](https://doi.org/10.1209/0295-5075/acfdc7) — Critical perspective naming nonlinearity and dissipation as the two structural obstacles.
- **Simulating unsteady flows on a superconducting quantum processor** — Zhaoyuan Meng, Jiarun Zhong, Shibo Xu, Ke Wang, et al. *Communications Physics*, 2024. `NISQ` `HW`
  [arXiv:2404.15878](https://arxiv.org/abs/2404.15878) · [doi](https://doi.org/10.1038/s42005-024-01845-w) — Two-dimensional unsteady flows run on ten superconducting qubits.
- **Potential quantum advantage for simulation of fluid dynamics** — Xiangyu Li, Xiaolong Yin, Nathan Wiebe, Jaehun Chun, et al. *Physical Review Research*, 2025. `FT`
  [arXiv:2303.16550](https://arxiv.org/abs/2303.16550) · [doi](https://doi.org/10.1103/PhysRevResearch.7.013036) — The most-cited optimistic case: Carleman-linearized lattice Boltzmann may reach turbulent regimes, argued from bounds and numerics rather than proof.
- **Detailed assessment of calculating drag force with quantum computers: Explicit time-evolution precludes exponential advantage for nonlinear differential equations** — John Penuel, Amara Katabarwa, Peter D. Johnson, Parker Kuklinski, et al. arXiv, 2024. `FT` `LIMIT`
  [arXiv:2406.06323](https://arxiv.org/abs/2406.06323) — A full fault-tolerant resource estimate for incompressible CFD; the gate counts are prohibitive.
- **An end-to-end quantum algorithm for nonlinear fluid dynamics with bounded quantum advantage** — David Jennings, Kamil Korzekwa, Matteo Lostaglio, Richard Ashworth, et al. *PRX Quantum*, 2026. `FT` `LIMIT`
  [arXiv:2512.03758](https://arxiv.org/abs/2512.03758) · [doi](https://doi.org/10.1103/xysy-q3fp) — End-to-end lattice-Boltzmann analysis that bounds the achievable gain over classical solvers to a polynomial in Reynolds number.

### Quantum-inspired tensor networks for flows

Classical algorithms borrowed from quantum many-body physics. They run on today's HPC.

- **A quantum-inspired approach to exploit turbulence structures** — Nikita Gourianov, Michael Lubasch, Sergey Dolgov, Quincy Y. van den Berg, et al. *Nature Computational Science*, 2022. `QI`
  [arXiv:2106.05782](https://arxiv.org/abs/2106.05782) · [doi](https://doi.org/10.1038/s43588-021-00181-1) — Founding paper: turbulent Navier–Stokes fields compressed and evolved as matrix product states.
- **Quantum-inspired framework for computational fluid dynamics** — Raghavendra D. Peddinti, Stefano Pisoni, Alessandro Marini, Philippe Lott, et al. *Communications Physics*, 2024. `QI`
  [arXiv:2308.12972](https://arxiv.org/abs/2308.12972) · [doi](https://doi.org/10.1038/s42005-024-01623-8) — A complete matrix-product-state solver for incompressible flow around immersed bodies.
- **Tensor networks enable the calculation of turbulence probability distributions** — Nikita Gourianov, Peyman Givi, Dieter Jaksch, Stephen B. Pope. *Science Advances*, 2025. `QI`
  [arXiv:2407.09169](https://arxiv.org/abs/2407.09169) · [doi](https://doi.org/10.1126/sciadv.ads5990) — Solves a 5+1-dimensional turbulence probability-density equation with orders of magnitude less memory than a finite-difference solver.
- **High-order tensor-train finite-volume methods for shallow-water equations** — M. Engin Danis, Duc P. Truong, Derek DeSantis, Jamie Lilly, et al. *Monthly Weather Review*, 2025. `QI`
  [arXiv:2408.03483](https://arxiv.org/abs/2408.03483) · [doi](https://doi.org/10.1175/MWR-D-24-0165.1) — A tensor-train solver for the shallow-water equations, published in a meteorology journal.

### Learning-based weather and climate models

- **Harnessing disordered-ensemble quantum dynamics for machine learning** — Keisuke Fujii, Kohei Nakajima. *Physical Review Applied*, 2017. `NISQ`
  [arXiv:1602.08159](https://arxiv.org/abs/1602.08159) · [doi](https://doi.org/10.1103/PhysRevApplied.8.024030) — The original quantum reservoir computing proposal, the basis of all chaotic-forecasting reservoir work.
- **Synthetic weather radar using hybrid quantum-classical machine learning** — Graham R. Enos, Matthew J. Reagor, Maxwell P. Henderson, Christina Young, et al. arXiv, 2021. `NISQ` `HW`
  [arXiv:2111.15605](https://arxiv.org/abs/2111.15605) — An early hybrid model trained on operational-style weather data and run on a Rigetti processor; results against classical models are mixed.
- **Hybrid quantum-classical reservoir computing of thermal convection flow** — Philipp Pfeffer, Florian Heyder, Jörg Schumacher. *Physical Review Research*, 2022. `NISQ` `HW`
  [arXiv:2204.13951](https://arxiv.org/abs/2204.13951) · [doi](https://doi.org/10.1103/PhysRevResearch.4.033176) — First quantum reservoir model of a Lorenz-type convection flow, run on an IBM device with up to seven qubits.
- **Potential of quantum scientific machine learning applied to weather modeling** — Ben Jaderberg, Antonio A. Gentile, Atiyo Ghosh, Vincent E. Elfving, et al. *Physical Review A*, 2024. `NISQ`
  [arXiv:2404.08737](https://arxiv.org/abs/2404.08737) · [doi](https://doi.org/10.1103/PhysRevA.110.052423) — First quantum physics-informed solution of the barotropic vorticity equation, in classical simulation.
- **Quantum neural networks for cloud cover parameterizations in climate models** — Lorenzo Pastori, Arthur Grundner, Veronika Eyring, Mierk Schwabe. *Machine Learning: Earth*, 2026. `NISQ`
  [arXiv:2502.10131](https://arxiv.org/abs/2502.10131) · [doi](https://doi.org/10.1088/3049-4753/ae4981) — A quantum neural network parameterization trained on ICON climate-model output; it matches, and does not beat, classical networks of equal size.

### Data assimilation and uncertainty quantification

- **Quantum amplitude amplification and estimation** — Gilles Brassard, Peter Høyer, Michele Mosca, Alain Tapp. *AMS Contemporary Mathematics*, 2002. `FT`
  [arXiv:quant-ph/0005055](https://arxiv.org/abs/quant-ph/0005055) · [doi](https://doi.org/10.1090/conm/305/05215) — Amplitude estimation, the source of the quadratic speedup for sampling problems.
- **Quantum speedup of Monte Carlo methods** — Ashley Montanaro. *Proceedings of the Royal Society A*, 2015. `FT`
  [arXiv:1504.06987](https://arxiv.org/abs/1504.06987) · [doi](https://doi.org/10.1098/rspa.2015.0301) — The near-quadratic speedup for expectation estimation behind any quantum ensemble or uncertainty-quantification claim.
- **Quantum data assimilation: A new approach to solving data assimilation on quantum annealers** — Shunji Kotsuki, Fumitoshi Kawasaki, Masanao Ohashi. *Nonlinear Processes in Geophysics*, 2024. `QA` `HW`
  [doi](https://doi.org/10.5194/npg-31-237-2024) — First data assimilation on a quantum annealer: 4D-Var for the 40-variable Lorenz-96 model recast as a QUBO and run on a D-Wave machine.
- **Quantum digital twins for uncertainty quantification** — Soronzonbold Otgonbaatar, Elise Jennings. arXiv, 2024. `NISQ`
  [arXiv:2410.23311](https://arxiv.org/abs/2410.23311) — Runs hybrid quantum ensembles on several noise-model twins of a real processor to quantify predictive uncertainty.
- **Quantum-ready formulation for uncompromised data assimilation with high-rank covariances** — Takemasa Miyoshi. *Physical Review Research*, 2026. `FT`
  [doi](https://doi.org/10.1103/x91t-v327) — Reformulates data assimilation as a saddle-point system suited to gate-model linear solvers, validated on Lorenz-96.

### Digital twins and HPC integration

- **The digital revolution of Earth-system science** — Peter Bauer, Peter D. Dueben, Torsten Hoefler, Tiago Quintino, et al. *Nature Computational Science*, 2021. `REV`
  [doi](https://doi.org/10.1038/s43588-021-00023-0) — Defines the exascale and digital-twin baseline that a quantum accelerator would have to beat.
- **Quantum computers for high-performance computing** — Travis S. Humble, Alexander McCaskey, Dmitry I. Lyakh, Meenambika Gowrishankar, et al. *IEEE Micro*, 2021. `REV`
  [doi](https://doi.org/10.1109/MM.2021.3099140) — Reference perspective on quantum processors as accelerators inside an HPC workflow.
- **Destination Earth – A digital twin in support of climate services** — Jörn Hoffmann, Peter Bauer, Irina Sandu, Nils Wedi, et al. *Climate Services*, 2023. `REV`
  [doi](https://doi.org/10.1016/j.cliser.2023.100394) — Reference description of the European climate digital twin program.

### Climate mitigation

Outside modeling, but where the fault-tolerant case is on firmest ground.

- **Elucidating reaction mechanisms on quantum computers** — Markus Reiher, Nathan Wiebe, Krysta M. Svore, Dave Wecker, et al. *PNAS*, 2017. `FT`
  [arXiv:1605.03590](https://arxiv.org/abs/1605.03590) · [doi](https://doi.org/10.1073/pnas.1619152114) — First detailed resource estimate for a classically hard catalysis problem (nitrogen fixation).
- **Quantum computing for energy systems optimization: Challenges and opportunities** — Akshay Ajagekar, Fengqi You. *Energy*, 2019. `QA` `NISQ`
  [arXiv:2003.00254](https://arxiv.org/abs/2003.00254) · [doi](https://doi.org/10.1016/j.energy.2019.04.186) — Early assessment of annealing and gate-model hardware on energy-system optimization problems.
- **Quantum computing enhanced computational catalysis** — Vera von Burg, Guang Hao Low, Thomas Häner, Damian S. Steiger, et al. *Physical Review Research*, 2021. `FT`
  [arXiv:2007.14460](https://arxiv.org/abs/2007.14460) · [doi](https://doi.org/10.1103/PhysRevResearch.3.033055) — Resource estimates for a CO₂-to-methanol catalytic cycle.
- **Opportunities for quantum computing within net-zero power system optimization** — Thomas Morstyn, Xiangyue Wang. *Joule*, 2024. `REV`
  [doi](https://doi.org/10.1016/j.joule.2024.03.020) — Maps quantum optimization onto unit commitment, flexibility coordination, and network planning.

## Part IV: Datasets, software, and community

### Datasets and benchmarks

**Earth observation**

| Dataset | What it is | Why it appears in quantum papers | Reference |
|---|---|---|---|
| [EuroSAT](https://github.com/phelber/EuroSAT) | 27,000 Sentinel-2 patches, 10 land-use classes, RGB and 13-band | The de facto benchmark for gate-based classifiers | [Helber et al. 2019](https://doi.org/10.1109/JSTARS.2019.2918242) |
| [UC Merced Land Use](https://www.tensorflow.org/datasets/catalog/uc_merced) | 21 classes × 100 aerial images at 0.3 m | Small, hard, high-resolution scenes for transfer learning | [Yang & Newsam 2010](https://doi.org/10.1145/1869790.1869829) |
| [NWPU-RESISC45](https://www.tensorflow.org/datasets/catalog/resisc45) | 31,500 images, 45 scene classes | Many-class stress test | [Cheng et al. 2017](https://doi.org/10.1109/JPROC.2017.2675998) |
| [BigEarthNet / reBEN](https://bigearth.net/) | 549,488 Sentinel-1/2 patch pairs, multi-label | Large multi-label benchmark; a test of data-loading cost | [Clasen et al. 2025](https://doi.org/10.1109/IGARSS55030.2025.11242834) |
| [So2Sat LCZ42](https://github.com/zhu-xlab/So2Sat-LCZ42) | Sentinel-1/2 patches labelled with local climate zones in 42 cities | Urban climate classification | [Zhu et al. 2020](https://doi.org/10.1109/MGRS.2020.2964708) |
| [SEN12MS](https://github.com/schmitt-muc/SEN12MS) | 180,662 Sentinel-1, Sentinel-2, and MODIS land-cover triplets | Multi-sensor fusion | [Schmitt et al. 2019](https://doi.org/10.5194/isprs-annals-IV-2-W7-153-2019) |
| [Hyperspectral scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes) | Indian Pines, Pavia University, Salinas, and others | Band selection, unmixing, tensor-network compression | maintained by the EHU computational intelligence group |
| [PolSF](https://github.com/liuxuvip/PolSF) | Labelled San Francisco PolSAR scenes | Polarimetric encodings | [Liu et al. 2019](https://arxiv.org/abs/1912.07259) |
| [38-Cloud](https://github.com/SorourMo/38-Cloud-A-Cloud-Segmentation-Dataset) | Landsat 8 patches with pixel-level cloud masks | Quantum-kernel cloud detection | [Mohajerani & Saeedi 2019](https://doi.org/10.1109/IGARSS.2019.8898776) |
| [Landsat 8 Biome](https://www.usgs.gov/landsat-missions/landsat-8-cloud-cover-assessment-validation-data) | 96 scenes with manual cloud masks | Cloud-detection validation | [Foga et al. 2017](https://doi.org/10.1016/j.rse.2017.03.026) |

[TorchGeo](https://github.com/torchgeo/torchgeo) provides PyTorch loaders for most of these.

**Weather, climate, and fluids**

| Dataset | What it is | Why it appears in quantum papers | Reference |
|---|---|---|---|
| [ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) | ECMWF global reanalysis, hourly, 1940 to present | Ground truth for any learned weather model | [Hersbach et al. 2020](https://doi.org/10.1002/qj.3803) |
| [CMIP6](https://pcmdi.llnl.gov/CMIP6/) | Coordinated multi-model climate projections | Climate emulation targets | [Eyring et al. 2016](https://doi.org/10.5194/gmd-9-1937-2016) |
| [WeatherBench 2](https://github.com/google-research/weatherbench2) | Evaluation framework for global data-driven forecasts | The classical baseline to beat | [Rasp et al. 2024](https://doi.org/10.1029/2023MS004019) |
| [ClimateBench](https://github.com/duncanwp/ClimateBench) | Benchmark for climate-projection emulators | Small enough for quantum models | [Watson-Parris et al. 2022](https://doi.org/10.1029/2021MS002954) |
| [ClimSim](https://github.com/leap-stc/ClimSim) | Multi-scale data for learned sub-grid parameterization | Parameterization is the most active quantum learning target | [Yu et al. 2023](https://arxiv.org/abs/2306.08754) |
| Lorenz-63 | Three-variable chaotic convection model | Standard toy system for reservoir computing | [Lorenz 1963](https://doi.org/10.1175/1520-0469%281963%29020%3C0130:DNF%3E2.0.CO;2) |
| Lorenz-96 | N-variable chaotic model | Standard toy system for data assimilation | [Lorenz 1996](https://www.ecmwf.int/en/elibrary/75462-predictability-problem-partly-solved) |
| [Johns Hopkins Turbulence Database](https://turbulence.idies.jhu.edu/home) | Direct numerical simulation turbulence fields | Tensor-network compression tests | [Li et al. 2008](https://doi.org/10.1080/14685240802376389) |
| [PDEBench](https://github.com/pdebench/PDEBench) | Burgers, Navier–Stokes, shallow water, and more | Shared PDE test cases | [Takamoto et al. 2022](https://arxiv.org/abs/2210.07182) |

### Software

| Package | Role | Status (November 2026) |
|---|---|---|
| [Qiskit](https://github.com/Qiskit/qiskit) · [Aer](https://github.com/Qiskit/qiskit-aer) | Gate-model SDK and noisy simulator | Active |
| [Qiskit Machine Learning](https://github.com/stfc/qiskit-machine-learning) | Quantum kernels, neural networks, classifiers | Active; moved from `qiskit-community` to `stfc` |
| [PennyLane](https://github.com/PennyLaneAI/pennylane) | Differentiable quantum programming; the most common framework in EO and climate code | Active |
| [Cirq](https://github.com/quantumlib/Cirq) · [TensorFlow Quantum](https://github.com/tensorflow/quantum) | Circuits and hybrid models on TensorFlow | Cirq active; TFQ maintained at low cadence |
| [D-Wave Ocean](https://github.com/dwavesystems/dwave-ocean-sdk) | QUBO formulation and annealer access | Active |
| [CUDA-Q](https://github.com/NVIDIA/cuda-quantum) | GPU-accelerated hybrid programming | Active |
| [QuEST](https://github.com/QuEST-Kit/QuEST) · [Qulacs](https://github.com/qulacs/qulacs) | Fast state-vector simulators | Active |
| [ITensors.jl](https://github.com/ITensor/ITensors.jl) · [quimb](https://github.com/jcmgray/quimb) · [TeNPy](https://github.com/tenpy/tenpy) | Tensor-network simulation | Active |
| [tntorch](https://github.com/rballester/tntorch) · [TensorLy](https://github.com/tensorly/tensorly) · [TensorKrowch](https://github.com/joserapa98/tensorkrowch) · [TorchMPS](https://github.com/jemisjoky/TorchMPS) | Tensor-network learning in PyTorch | tntorch and TorchMPS quiet since 2024 |
| [QuASK](https://github.com/CERN-QTI/QuASK) | Quantum-kernel design and evaluation | Quiet since 2024 |
| [qml-benchmarks](https://github.com/XanaduAI/qml-benchmarks) | Code and data behind the Bowles–Ahmed–Schuld benchmark | Quiet since 2025 |
| [Azure Quantum Resource Estimator](https://github.com/microsoft/qdk) · [Qualtran](https://github.com/quantumlib/Qualtran) | Fault-tolerant resource estimation | Active |
| [qlbm](https://github.com/QCFD-Lab/qlbm) | Quantum lattice Boltzmann framework | Active |
| [Qadence](https://github.com/pasqal-io/qadence) | Differentiable quantum circuits for differential equations | Marked not actively maintained |

### Code released with the papers

| Repository | Accompanies | Framework |
|---|---|---|
| [ESA-PhiLab/QNN4EO](https://github.com/ESA-PhiLab/QNN4EO) | Sebastianelli et al. 2022, hybrid quantum CNN on EuroSAT | Qiskit; archived |
| [QML4EO-tutorial](https://github.com/alessandrosebastianelli/QML4EO-tutorial) | Step-by-step version of the same model | PennyLane, PyTorch |
| [hqm](https://github.com/alessandrosebastianelli/hqm) | Library of hybrid quantum layers for EO tasks | PennyLane |
| [svm_quantum-annealer](https://gitlab.jsc.fz-juelich.de/cavallaro1/svm_quantum-annealer) | Cavallaro et al. 2020, SVM ensembles on D-Wave | D-Wave Ocean |
| [quantum-svm-algorithms-for-rs-data-classification](https://gitlab.jsc.fz-juelich.de/sdlrs/quantum-svm-algorithms-for-rs-data-classification) | Delilbasic et al. 2021, annealing and circuit SVMs | D-Wave Ocean, Qiskit |
| [MQT ProblemSolver](https://github.com/munich-quantum-toolkit/problemsolver) | Quetschlich et al. 2023, satellite mission planning | Qiskit |
| [pastori26MLEarth_QNN-cloudcover](https://github.com/EyringMLClimateGroup/pastori26MLEarth_QNN-cloudcover) | Pastori et al. 2026, cloud-cover parameterization | PennyLane, JAX |
| [Stability_QRC_GS](https://github.com/MagriLab/Stability_QRC_GS) | Quantum reservoir computing on Lorenz systems | Qiskit |
| [Quantum-PDE-Benchmark](https://github.com/comp-physics/Quantum-PDE-Benchmark) | Near-term quantum PDE solvers under hardware noise | Qiskit |
| [Turbulence MPS capsule](https://doi.org/10.25592/uhhfdm.14234) | Gourianov et al. 2022, tensor-network turbulence | MATLAB, C |

No public code was found for several of the landmark papers: the quantum-kernel
cloud detection of Miroszewski et al., the mission-planning study of
Rainjonneau et al., the weather-modeling work of Jaderberg et al., the synthetic
radar study of Enos et al., and the tensor-network CFD framework of Peddinti et al.

### Programs and communities

- [ESA Φ-lab QC4EO initiative](https://philab.esa.int/exploring-new-frontiers-with-qc4eo-at-esa-%cf%86-lab/): ESA's umbrella for quantum computing in Earth observation, including the [QC4EO](https://eo4society.esa.int/projects/qc4eo-study/) and [QA4EO](https://eo4society.esa.int/projects/qa4eo-study/) studies and an on-premises [quantum computer at ESRIN](https://www.esa.int/articles/about-us/directorates/earth-observation-programs/esa-brings-quantum-computing-to-earth-observation) announced in 2026.
- [IEEE GRSS QUEST](https://www.grss-ieee.org/technical-committees/quantum-earth-science-and-technology-quest/): the Quantum Earth Science and Technology technical committee, with working groups on quantum computing and quantum sensing for EO. Its [GitHub organization](https://github.com/IEEE-QUEST-QC4EO) hosts symposium material.
- [IEEE GRSS HDCRS](https://www.grss-ieee.org/community/groups-initiatives/high-performance-and-disruptive-computing-in-remote-sensing-hdcrs/): working group on high-performance and disruptive computing in remote sensing; runs an annual summer school with a quantum day.
- [DLR Quantum Computing Initiative](https://qci.dlr.de/en/) and its [Klim-QML](https://qci.dlr.de/en/klim-qml/) project on quantum machine learning for climate-model parameterization (2022–2027).
- [JUNIQ](https://www.fz-juelich.de/en/jsc/systems/quantum-computing/juniq-facility): Jülich's user facility for annealers and gate machines, used for most of the European annealing work above.
- [NASA QuAIL](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/nasa-quail/): NASA Ames Quantum Artificial Intelligence Laboratory.
- [EuroHPC quantum computers](https://www.eurohpc-ju.europa.eu/quantum-technologies/quantum-computing-access_en) and [FiQCI](https://fiqci.fi/): quantum processors coupled to European supercomputers, including LUMI.
- [Destination Earth](https://destination-earth.eu/): the European digital twin of the Earth, the stated long-term target of much of this work. It has no quantum component in operation.
- [CERN Open Quantum Institute](https://open-quantum-institute.cern/): use-case program organized around the Sustainable Development Goals.
- [QC4PDE consortium](https://qc4pde.github.io/index.html): founded in 2026 around quantum algorithms for PDEs, with weather and climate among its application areas.
- [US CLIVAR workshop on quantum computing and sensing for weather and climate](https://usclivar.org/meetings/quantum-computing) (August 2026).

No formal quantum program was found at ECMWF, NOAA, NCAR, or the UK Met Office.

### Courses and tutorials

- [Tutorial on quantum computing for Earth observation](https://www.grss-ieee.org/events/tutorial-on-quantum-computing-for-earth-observation/) (Cavallaro and Delilbasic, M2GARSS 2024), with [slides](https://www.grss-ieee.org/wp-content/uploads/2024/04/Tutorial_QC4EO_IEEE_M2GARSS_2024.pdf) and [notebooks](https://github.com/delilbasic/m2garss24-QC4EO).
- [HDCRS summer school 2026, quantum day](https://github.com/delilbasic/hdcrs-school-2026): quantum kernels and hybrid segmentation networks on EO data.
- [QC4EO slide deck](https://github.com/alessandrosebastianelli/qc4eo-slides): five lecture modules.
- PennyLane demos closest to the EO literature: [quanvolution](https://pennylane.ai/demos/tutorial_quanvolution), [quantum kernels](https://pennylane.ai/demos/tutorial_kernels_module), [quantum transfer learning](https://pennylane.ai/demos/tutorial_quantum_transfer_learning), [data re-uploading](https://pennylane.ai/demos/tutorial_data_reuploading_classifier).
- [IBM Quantum Learning: Quantum machine learning](https://quantum.cloud.ibm.com/learning/en/courses/quantum-machine-learning).
- [D-Wave problem formulation guide](https://www.dwavequantum.com/media/bu0lh5ee/problem-formulation-guide-2022-01-10.pdf): how to write a problem as a QUBO.
- [Lecture notes on quantum algorithms for scientific computation](https://arxiv.org/abs/2201.08309) (Lin Lin): the right starting point for linear systems and differential equations.
- [Lecture notes on quantum algorithms](https://www.cs.umd.edu/~amchilds/qa/) (Andrew Childs).
- [Solving PDEs with quantum computers](https://github.com/comp-physics/qce23-qpde-tutorial) (IEEE Quantum Week 2023 tutorial).

### Venues

- *IEEE JSTARS* special issue [Quantum Computing for Earth Observation](https://www.grss-ieee.org/events/special-issue-on-quantum-computing-for-earth-observation/) (papers appeared 2023–2024).
- IGARSS, where many of the first demonstrations in Part II were published.
- [QC4EO Symposium](https://ieee-quest-qc4eo.github.io/qc4eo-symposium-2026/) (IEEE GRSS QUEST, first held October 2026).
- [QC4PDE workshop](https://qc4pde.github.io/events/2026-qce/index.html) at IEEE Quantum Week.

### Related lists

- [awesome-QC4EO](https://github.com/alessandrosebastianelli/awesome-QC4EO): a year-sorted list of quantum computing for EO papers.
- [awesome-quantum-software](https://github.com/qosf/awesome-quantum-software): the best-maintained general list of quantum software.
- [awesome-quantum-machine-learning](https://github.com/krishnakumarsekar/awesome-quantum-machine-learning).

## Benchmarks

[`benchmarks/`](benchmarks/) implements method papers from Parts II and III
numerically and tests each on data it has not seen: hyperspectral classifiers on
blocks of the scene held out from training, forecasting and assimilation methods
on trajectory segments held out from tuning, and a learned parameterization in
climates it was not trained in. Gate-based circuits are simulated
exactly and annealing formulations are solved by simulated annealing, so the
results test the formulations, not the hardware.

- [Results, figures, and tables](benchmarks/RESULTS.md)
- [The same as a technical report (PDF): data, models, benchmark design, results, discussion, conclusion](report/QC4SI_technical_report.pdf)
- [The short form as a paper (PDF): five research questions and their answers](report/QC4SI_paper.pdf)
- [What is implemented, what is not, and how to run it](benchmarks/README.md)
- [Guide for an agent working in the repository](AGENTS.md)

What the benchmarks found, in short (the numbers are in the results report):

- **The inputs matter more than the model.** Spatial features raise the
  accuracy by 6 to 31 points, whereas the models differ by 2 to 5 points on
  the same features.
- **On the same inputs, quantum models match classical ones and do not beat
  them.** In 48 direct comparisons, the model is level with its classical
  counterpart in 22, behind in 24, and ahead in 2; where it is ahead, another
  classical model is more accurate. Where a quantum kernel scored like an RBF
  kernel, it turned out to be close to one. No result here shows a quantum
  advantage.
- **Accuracy on randomly drawn pixels does not carry over to unseen ground.**
  Models near 99% under the usual protocol lose many points on blocks of the
  scene that were held out from training.
- **Annealing formulations reproduce their classical counterparts** when the
  QUBO is solved by simulated annealing, and no more.
- **More capacity is not more accuracy, and no quantum model is ahead in a
  paired test.** Effective dimension does not track accuracy on unseen ground, and
  over ten training draws no gate model beats classical models on the same
  inputs at any training size.
- **Inside a running model, a circuit is as good as a network of its size,
  until the climate changes.** As the parameterization of a two-scale
  Lorenz-96 model, a five-qubit circuit matches an MLP with the same number of
  parameters at the forcing it was trained on, and it needs only about 100
  shots per call. At stronger forcings it loses more than the MLP, because a
  circuit is periodic in its inputs and turns back beyond the range it was
  trained on.
- **How a circuit reads its inputs decides what it does where it has no
  data.** With every input squashed and every input scale limited to one
  radian, the same circuit keeps most of its skill at the stronger forcings
  and stays close to the MLP, not ahead of it. On held-out blocks of
  hyperspectral scenes the same bound does not help, because the inputs stay
  inside their training range there.

![Industrial, residential, or rest on a Sentinel-2 scene of Berlin that is in no training set: four models, each model's own map above and the map after edge-aware voting below](benchmarks/results/eo/visuals/berlin_voting_three.jpg)

*Models trained on EuroSAT, applied to a Sentinel-2 scene of Berlin that is in
no training set. Contains modified Copernicus Sentinel data 2026; reference
land use © OpenStreetMap contributors.*

![Pavia University hyperspectral scene, on blocks held out from training: four models, each model's errors above and its errors after edge-aware voting below, drawn on the false-colour image](benchmarks/results/hyperspectral/visuals/pavia_u_voting_models_errors_overlay.jpg)

*The same view for a hyperspectral scene: Pavia University, scored on blocks of
the scene that were held out from training. Four models, each model's own map
above and the map after edge-aware voting below, drawn on the false-colour
image (light blue: correct class, red: wrong class). Scene credits are in
[ATTRIBUTION.md](ATTRIBUTION.md).*

## Contributing

The bar for inclusion is in [CONTRIBUTING.md](CONTRIBUTING.md): a work is
listed only if it originated an approach, demonstrated it first, proved a
limit, maps the field, or is infrastructure the rest depends on.

Every arXiv ID and DOI in this file is checked against arXiv, Crossref, and
DataCite, and the registered title is compared with the title listed here:

```bash
python3 scripts/check_refs.py README.md --bib references.bib
```

## Citing

[`references.bib`](references.bib) holds a BibTeX entry for every paper in
Parts I–III that has an arXiv ID or DOI. It is generated from registry
metadata by the command above.

### How to cite this repository

Cite the paper, [arXiv:2612.11867](https://arxiv.org/abs/2612.11867), when you
use a result, a figure, or the code of this repository:

```bibtex
@misc{otgonbaatar2026benchmarking,
  author        = {Otgonbaatar, Soronzonbold},
  title         = {Benchmarking Quantum Models for Climate Modeling and Earth Observation: Capacity, Generalization, and Potential Quantum Advantage},
  year          = {2026},
  eprint        = {2612.11867},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2612.11867}
}
```

The same citation is in [`CITATION.cff`](CITATION.cff), which GitHub shows
under "Cite this repository".

## For AI agents and language models

The repository is laid out so that a language model can find a fact without
reading everything.

- [`llms.txt`](llms.txt), at
  `https://raw.githubusercontent.com/sozoluffy/QC4SI/main/llms.txt`: one page
  with what the repository is, the findings of the benchmark, the research
  questions with their answers, and links to every file below as plain text.
- [`benchmarks/results/summary.json`](benchmarks/results/summary.json), at
  `https://raw.githubusercontent.com/sozoluffy/QC4SI/main/benchmarks/results/summary.json`:
  the same findings as data, with every comparison of a quantum, annealing, or
  tensor-network model with its classical counterpart.
- [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md), at
  `https://raw.githubusercontent.com/sozoluffy/QC4SI/main/benchmarks/RESULTS.md`:
  every result with its tables; the source of truth for a number.
- [`AGENTS.md`](AGENTS.md), at
  `https://raw.githubusercontent.com/sozoluffy/QC4SI/main/AGENTS.md`: the short
  guide for an agent that works in the repository, with the map, the commands,
  and the rules.

All of these are generated from the result files or cut from the paper, so
they agree with each other. No result here shows a quantum advantage, and a
summary of this repository should not say that one does.

## How this repository was built

The reading list and the benchmark suite were written with AI coding agents
working under the direction of the author. Every arXiv ID and DOI in the list
is checked against the registries by script, and every number in the benchmark
report is generated from result files that the code wrote.

## License and attribution

- Code, reading list, text, reports, figures, and result files:
  [CC BY-NC 4.0](LICENSE). They are free to use, change, and share for
  non-commercial purposes with credit. A commercial use needs permission.
- One result file derived from OpenStreetMap is under the Open Database
  License; satellite imagery, land-cover data, and the hyperspectral scenes
  carry the credits of their sources.

The details are in [ATTRIBUTION.md](ATTRIBUTION.md).
