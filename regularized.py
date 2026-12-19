import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',default='data/treasury_yields.csv'); p.add_argument('--eda-only',action='store_true'); p.add_argument('--draws',type=int,default=2000); p.add_argument('--tune',type=int,default=2000); p.add_argument('--decay',type=float,default=.0609); p.add_argument('--prior-scale',type=float,default=1); p.add_argument('--sigma-floor',type=float,default=.02); p.add_argument('--cores',type=int,default=4); p.add_argument('--out',default='outputs/regularized'); args=p.parse_args()
    out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
    cols=['DGS3MO','DGS6MO','DGS1','DGS2','DGS3','DGS5','DGS7','DGS10','DGS20','DGS30']; tau=np.array([3,6,12,24,36,60,84,120,240,360]); names=['Level','Slope','Curvature']
    d=pd.read_csv(args.csv,parse_dates=['observation_date']).sort_values('observation_date'); d=d[d.observation_date.between('2016-01-01','2025-12-31')]; assert not d.observation_date.duplicated().any(); m=d.dropna(subset=cols).groupby(d.observation_date.dt.to_period('M')).tail(1); assert len(m)==120
    m.to_csv(out/'monthly.csv',index=False); y=m[cols].to_numpy(); dates=m.observation_date.to_numpy(); a=-np.expm1(-args.decay*tau)/(args.decay*tau); X=np.column_stack([np.ones(10),a,a-np.exp(-args.decay*tau)]); ols=np.linalg.lstsq(X,y.T,rcond=None)[0].T; fit=ols@X.T
    metrics=lambda f: {'RMSE':np.sqrt(np.mean((y-f)**2)),'MAE':np.mean(np.abs(y-f))}
    pd.DataFrame([metrics(fit)],index=['OLS']).to_csv(out/'benchmark.csv'); m[cols].describe().to_csv(out/'descriptive.csv')
    idx=[0,50,83,119]
    for i in idx: plt.plot(tau/12,y[i],marker='o',label=str(m.observation_date.iloc[i].date()))
    plt.xlabel('Maturity (years)'); plt.ylabel('Yield (%)'); plt.legend(); plt.tight_layout(); plt.savefig(out/'yield_curves.png',dpi=200); plt.close()
    print('Rows:',len(d),'Complete:',len(d.dropna(subset=cols)),'Monthly:',len(m),'OLS:',metrics(fit),flush=True)
    if args.eda_only: return
    import pymc as pm
    import pytensor.tensor as pt
    import arviz as az
    coords={'month':m.observation_date.dt.strftime('%Y-%m').tolist(),'factor':names,'maturity':cols}
    with pm.Model(coords=coords) as model:
        mu = pm.Normal('mu', mu=[3, 0, 0], sigma=3*args.prior_scale, dims='factor')
        phi = pm.Uniform('phi', lower=-1, upper=1, dims='factor')
        q = pm.HalfNormal('q', sigma=1*args.prior_scale, dims='factor')

        sigma_raw = pm.HalfNormal(
            'sigma_raw',
            sigma=.5*args.prior_scale,
            dims='maturity'
        )

        sigma = pm.Deterministic(
            'sigma',
            args.sigma_floor + sigma_raw,
            dims='maturity'
        )

        f = pm.Flat('f', dims=('month', 'factor'), initval=ols)
        # Centered stationary AR(1) density, with explicit initial distribution.
        pm.Potential('initial',pm.logp(pm.Normal.dist(mu=mu,sigma=q/pt.sqrt(1-phi**2)),f[0]).sum())
        pm.Potential('transition',pm.logp(pm.Normal.dist(mu=mu+phi*(f[:-1]-mu),sigma=q),f[1:]).sum())
        pm.Normal('y',mu=pt.dot(f,X.T),sigma=sigma,observed=y,dims=('month','maturity'))
        idata = pm.sample(
            draws=args.draws,
            tune=args.tune,
            chains=4,
            cores=args.cores,
            target_accept=0.95,
            max_treedepth=12,
            random_seed=431,
            init="jitter+adapt_diag"
        )
        pm.sample_posterior_predictive(idata,random_seed=432,extend_inferencedata=True)
    idata.to_netcdf(out/'posterior.nc'); summary=az.summary(idata,var_names=['mu','phi','q','sigma','f'],hdi_prob=.95); summary.to_csv(out/'posterior_summary.csv'); print(summary.loc[~summary.index.str.startswith('f[')].to_string()); print('Divergences:',int(idata.sample_stats.diverging.sum())); print('Max Rhat:',summary.r_hat.max(),'Min bulk ESS:',summary.ess_bulk.min(),'Min tail ESS:',summary.ess_tail.min())
    az.plot_trace(idata,var_names=['mu','phi','q']); plt.tight_layout(); plt.savefig(out/'trace.png',dpi=180); plt.close('all')
    az.plot_trace(
        idata,
        var_names=["sigma"],
        compact=False
    )
    plt.tight_layout()
    plt.savefig(out / "trace_sigma.png", dpi=180)
    plt.close("all")
    fdraw=idata.posterior.f.values; fmean=fdraw.mean(axis=(0,1)); lo,hi=np.quantile(fdraw,[.025,.975],axis=(0,1)); fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
    for k,ax in enumerate(axes): ax.plot(dates,fmean[:,k]); ax.fill_between(dates,lo[:,k],hi[:,k],alpha=.25); ax.set_ylabel(names[k]+' (%)')
    fig.tight_layout(); fig.savefig(out/'factors.png',dpi=200); plt.close(fig)
    bfit=fmean@X.T; pd.DataFrame([metrics(fit),metrics(bfit)],index=['OLS','Bayesian']).to_csv(out/'benchmark.csv')
    rep=idata.posterior_predictive.y.values; l,h=np.quantile(rep,[.025,.975],axis=(0,1)); pd.DataFrame({'maturity':cols,'coverage':((y>=l)&(y<=h)).mean(axis=0),'mean_residual':(y-bfit).mean(axis=0),'lag1_residual_corr':[np.corrcoef(r[:-1],r[1:])[0,1] for r in (y-bfit).T]}).to_csv(out/'ppc.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(9,6));
    for i,ax in zip(idx,axes.flat):
        ax.scatter(tau/12,y[i],label='Observed'); ax.plot(tau/12,bfit[i],label='Bayesian'); ax.plot(tau/12,fit[i],ls='--',label='OLS'); ax.fill_between(tau/12,l[i],h[i],alpha=.2); ax.set_title(str(m.observation_date.iloc[i].date())); ax.set_xlabel('Years'); ax.set_ylabel('Yield (%)')
    axes.flat[0].legend(); fig.tight_layout(); fig.savefig(out/'fitted.png',dpi=200); plt.close(fig)
    plt.figure(figsize=(10, 5))

    for j, col in enumerate(cols):
        plt.plot(
            dates,
            y[:, j] - bfit[:, j],
            label=col,
            alpha=0.75
        )

    plt.axhline(0, color="black", lw=0.7)
    plt.ylabel("Residual (percentage points)")
    plt.xlabel("Year")
    plt.legend(ncol=5, fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "residuals.png", dpi=200)
    plt.close()

if __name__ == "__main__":
    main()

