# Fourier series and the Gibbs phenomenon

**What happens to the first peak when we add more sine waves?** Doubling the number of terms halves the distance from the peak to the jump. The peak gets slightly lower, but the overshoot settles at about **8.95% of the jump**.

![The first peaks of three Fourier sums move towards zero as N increases from 4 to 16 to 64. Their heights approach 1.179.](resultats/first_peak.png)

[Open the notebook](fourier_gibbs.ipynb) · [Read the Python code](fourier_gibbs.py) · [See the numerical results](resultats/mesures.csv)

The notebook and code comments are in French. The notebook includes the plots and computed values, so you can read it without running Python.

## Why the peak persists

The square wave jumps from $-1$ to $1$ at the origin. Its first $N$ odd harmonics give the partial sum

$$
S_N(x)=\frac{4}{\pi}\sum_{k=0}^{N-1}\frac{\sin((2k+1)x)}{2k+1}.
$$

At every fixed point in $(0,\pi)$ the sums approach $1$. Following the first peak is a different experiment because its position changes with $N$. The derivative changes sign from positive to negative at $x_N=\pi/(2N)$. The peak height $M_N=S_N(x_N)$ approaches

$$
G=\frac{2}{\pi}\int_0^\pi \frac{\sin u}{u}\,du \approx 1.178979744.
$$

The overshoot is $G-1$. Dividing it by the full jump of $2$ gives the fraction shown above.

## Three numerical checks

| Question | Method | Result |
| --- | --- | --- |
| [Where is the peak?](resultats/03_premier_maximum.png) | Find the first change of sign of the cosine sum by bisection. | $Nx_N$ agrees with $\pi/2$ for the tested values of $N$. |
| [How high does it get?](resultats/04_constante_gibbs.png) | Evaluate the integral independently using Simpson’s rule. | $G\approx 1.178979744$. |
| [How fast does the height converge?](resultats/05_vitesse_convergence.png) | Fit the log of the absolute error against the log of $N$ for the last six powers of two. | The slope is $-2.000026$. At $N=1024$, the scaled error $N^2(M_N-G)$ is about $0.08333334$, close to $1/12$. |

The notebook also compares [pointwise and uniform convergence](resultats/02_erreur_et_saut.png) and shows [how the square wave takes shape](resultats/01_sommes_partielles.png).

## Run locally

From the project directory, install the two dependencies and run the experiments.

```bash
python -m pip install -r requirements.txt
python fourier_gibbs.py
```

This regenerates five figures and a table in `resultats/` and runs seven numerical checks. The table uses semicolons and decimal commas.

For the [interactive explorer](explorer.py), run `python explorer.py` in a desktop Python environment with an interactive Matplotlib backend. Move the slider from 8 to 16 to 32. The left panel keeps the horizontal scale fixed. The right panel uses $u=2Nx$ to keep the first peak at $u=\pi$.

Run `python figure_profil.py` to recreate the comparison at the top of this page.
