# Heuristics for allocation

Correlation estimation with many assets is difficult as the number of needed points grow large; one solution may be to impose some other constraints on the optimization but we still have numerical imprecisions. With this, it is normal to resort to approximations or even disregard correlations completely. When pairwise correlations are difficult to estimate, we may still know which instruments share sources of risk. We want a rule that uses those memberships to adjust each standalone weight.

Let $\mu$ and $C$ be the mean and covariance of excess returns. Write $\sigma_i$ for volatility, $R$ for the correlation matrix, $u_i=\sigma_iw_i$ for the position in volatility units and $f_i=\mu_i/\sigma_i$ for the expected Sharpe ratio. Maximize growth rate gives

$$
\max_w\left(\mu^\top w-\tfrac12w^\top Cw\right)
\quad\Longleftrightarrow\quad
\max_u\left(f^\top u-\tfrac12u^\top Ru\right)
$$

The optimal allocation solves $Ru=f$. With $R=I$, each asset receives its standalone optimal weight $w_i=\mu_i/\sigma_i^2$.


## Model for correlation matrix

Assign each asset to one group in each dimension $d$, such as asset class and country. Suppose members share a common shock with the same loading $\sqrt{\alpha_d}$ in standardized return units. If distinct shocks are uncorrelated and have unit variance, sharing a group adds $\alpha_d$ to pairwise correlation. With the remaining variance specific to each asset,

Consider that we can approximate the correlation matrix with the following form:


$$
R=\alpha_0I+\sum_d\alpha_d Z_dZ_d^\top,
\qquad \alpha_d\geq0,\qquad \alpha_0=1-\sum_d\alpha_d>0
$$

Where $Z_d$ is a membership matrix. As an example, let's say we have two bonds and one equity on our portfolio; along this grouping dimension $d$ (which represents an asset class)


$$
Z_{\rm class}=
\begin{pmatrix} 1 & 0 \\\\ 1 & 0 \\\\ 0 & 1 \end{pmatrix},
\qquad
Z_{\rm class}^\top u=
\begin{pmatrix} u_A+u_B \\\\ u_C \end{pmatrix},
\qquad
Z_{\rm class}Z_{\rm class}^\top=
\begin{pmatrix} 1 & 1 & 0 \\\\ 1 & 1 & 0 \\\\ 0 & 0 & 1 \end{pmatrix}
$$


In this case, $\alpha$ represents the constribution to the total correlation from the fact that both bonds are in the same group - we can attribute an assumed correlation to assets in that class which tend to be similar. In each dimension, attribure a singleton group to assets that are not grouped (will be seen later why this is needed).



Let $\mathcal G_d$ be the groups in dimension $d$ (in the previous example, in that dimension we have a group with bonds and a singleton group with the other asset). Portfolio variance is

$$
u^\top Ru=\alpha_0\sum_i u_i^2+
\sum_d\alpha_d\sum_{g\in\mathcal G_d}\left(\sum_{i\in g}u_i\right)^2
$$

For any group of size $n_g$, the squared total satisfies

$$
n_g\sum_{i\in g}u_i^2-\left(\sum_{i\in g}u_i\right)^2 =\sum_{\substack{i < j \\ i,j \in g}}(u_i-u_j)^2\geq0
$$

Replacing each squared total by its upper bound and collecting the coefficients of $u_i^2$ gives

$$
u^\top Ru\leq\sum_i p_i u_i^2,\qquad
p_i=\alpha_0+\sum_d\alpha_d n_{d,i}
=1+\sum_d\alpha_d(n_{d,i}-1)
$$

$n_{d,i}$ is the number of elements of the group in dimension $d$ that contains asset $i$, including itself. 

## Optimization of growth rate bound

With the previous result, it is possible to bound the growth rate

$$
f^\top u-\tfrac12u^\top Ru
\geq\sum_i\left(f_i u_i-\tfrac12p_i u_i^2\right)
$$

Maximizing the lower bound in optimal growth rate gives (problem is separable for each $u_i$)

$$
\displaystyle \widetilde w_i=\frac{\mu_i}{\sigma_i^2}\, \frac{1}{1+\sum_d\alpha_d(n_{d,i}-1)}
$$

This provides a easy way to penalize for groups with similar correlations; with the previous example, we would decrease the allocation in bonds by $\frac{1}{2}$ with $\alpha \rightarrow 1$ - it is a intuitive solution to penalize by how many assets are in the same group; this formula just generalized the intuition.


### Other preferences

The previous model is intuitive because it makes sense that similar assets may share high correlations (or at least, is a good way to have less parameters to estimate) but it may be the case that one want's to penalize concentration of weights with some other criteria - for example, countrywise concentration (recall that here we are talking about concentration penalties and not modeling the correlation by assuming a simpler model like all bonds have the same correlation between them). For this end consider

- The first $d_1$ dimensions describe shared correlations. Dimension $k$ has membership matrix $Z_k$ and correlation contribution $\alpha_k$.
- The next $d_2$ dimensions describe groups whose aggregate exposure we want to penalize. Dimension $\ell$ in this second set has membership matrix $Y_\ell$ and penalty coefficient $\lambda_\ell\geq0$.

As before, each instrument belongs to one group in each dimension. The correlation model uses only the first set:

$$
R=\alpha_0 I+\sum_{k=1}^{d_1}\alpha_k Z_kZ_k^\top,
\qquad \alpha_0=1-\sum_{k=1}^{d_1}\alpha_k>0.
$$

For the second set, $Y_\ell^\top u$ lists the total positions in each group. In the previous example this would give $\|Y_\ell^\top u\|^2=(u_A+u_B)^2+u_C^2$. A way to optimize growth rate with this penalty is to write:

$$
\max_u\left[
f^\top u-\frac12u^\top Ru
-\frac12\sum_{\ell=1}^{d_2}\lambda_\ell\|Y_\ell^\top u\|^2
\right]
$$

Note that $\|Y_\ell^\top u\|^2 = u^T Y_\ell Y_\ell^\top u$. Analogue to what was done previously, let $n_{k,i}$ be the number of member in the group of dimension $k$ that contain $i$ and $s_{\ell,i}$ the number of members in the group of dimension $\ell$ that contain $i$. The combined coefficient of $u_i^2$ in the bound is

$$
p_i^H=
\underbrace{1+\sum_{k=1}^{d_1}\alpha_k(n_{k,i}-1)}_{\text{correlation penalty}}
+\underbrace{\sum_{\ell=1}^{d_2}\lambda_\ell s_{\ell,i}}_{\text{concentration penalty}}
$$

The only difference is that the concentration term counts the instrument itself. Write $s_{\ell,i}=1+(s_{\ell,i}-1)$. Defining $\Lambda=\sum_{\ell=1}^{d_2}\lambda_\ell$ and factoring out $1+\Lambda$ gives

$$
p_i^H=(1+\Lambda)\left[
1+\sum_{k=1}^{d_1}\frac{\alpha_k}{1+\Lambda}(n_{k,i}-1)
+\sum_{\ell=1}^{d_2}\frac{\lambda_\ell}{1+\Lambda}(s_{\ell,i}-1)
\right]
$$

The expression in brackets has the same form of the previous correlation penalty. Define

$$
\alpha_k^{\rm eff}=\frac{\alpha_k}{1+\Lambda},
\qquad
\alpha_{d_1+\ell}^{\rm eff}=\frac{\lambda_\ell}{1+\Lambda}
$$

These coefficients sum to less than one because $\sum_k\alpha_k<1$. Substituting into the conservative weight gives

$$
\displaystyle
\widetilde w_i=\frac{\mu_i/\sigma_i^2}{p_i^H}
\propto
\frac{\mu_i}{\sigma_i^2}
\frac{1}{1+\sum_{d=1}^{d_1+d_2}\alpha_d^{\rm eff}(n_{d,i}-1)}
$$

So, considering relative weights (and in the end they will get renormalized in some way for proper leverage), we see that we can use the same idea to penalize groupings without assuming that they should share similar correlations.

