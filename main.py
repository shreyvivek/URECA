import lib.tf_silent
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os
import csv
from scipy.stats import spearmanr
from lib.pinn import PINN
from lib.network import Network
from lib.optimizer import L_BFGS_B

# ========== Fixing Randomness ==========
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

if __name__ == '__main__':
    """
    Adaptive architecture selection for PINN model on Burgers' equation.
    Uses early training to select best architecture, then fully trains selected architecture.
    All experiments use fixed random seed for reproducibility.
    """
    
    # ========== Configuration ==========
    ARCH_CANDIDATES = {
        "small":  [32, 16, 32],
        "medium": [64, 64, 64],
        "large":  [128, 128, 128],
    }
    
    # Training budgets
    FULL_MAXITER = 5000
    PROBE_BUDGETS = [100, 300, 600]
    ALPHAS = [1, 5, 10]  # PDE upweighting factors for probe scoring
    
    # Training configuration
    num_train_samples = 10000
    num_test_samples = 1000
    nu = 0.01 / np.pi
    
    # ========== Generate Training Data ONCE (reused for all experiments) ==========
    print("Generating training data (reused across all experiments)...")
    tx_eqn = np.random.rand(num_train_samples, 2)          # t_eqn =  0 ~ +1
    tx_eqn[..., 1] = 2 * tx_eqn[..., 1] - 1                # x_eqn = -1 ~ +1
    tx_ini = 2 * np.random.rand(num_train_samples, 2) - 1  # x_ini = -1 ~ +1
    tx_ini[..., 0] = 0                                     # t_ini =  0
    tx_bnd = np.random.rand(num_train_samples, 2)          # t_bnd =  0 ~ +1
    tx_bnd[..., 1] = 2 * np.round(tx_bnd[..., 1]) - 1      # x_bnd = -1 or +1
    # create training output
    u_eqn = np.zeros((num_train_samples, 1))               # u_eqn = 0
    u_ini = np.sin(-np.pi * tx_ini[..., 1, np.newaxis])    # u_ini = -sin(pi*x_ini)
    u_bnd = np.zeros((num_train_samples, 1))               # u_bnd = 0

    x_train = [tx_eqn, tx_ini, tx_bnd]
    y_train = [ u_eqn,  u_ini,  u_bnd]
    
    # ========== Helper Function for Loss Component Decomposition ==========
    def compute_loss_components(pinn_model, x_train, y_train):
        """
        Computes component-wise MSE losses for PINN outputs:
          pinn_model outputs: [u_eqn, u_ini, u_bnd]
          y_train targets:    [u_eqn, u_ini, u_bnd]
        Returns dict with float values:
          {"loss_eqn": ..., "loss_ini": ..., "loss_bnd": ..., "loss_total": ...}
        """
        # Ensure TF tensors float32
        x_tf = [tf.constant(x, dtype=tf.float32) for x in x_train]
        y_tf = [tf.constant(y, dtype=tf.float32) for y in y_train]
        
        preds = pinn_model(x_tf, training=False)  # list of 3 tensors
        
        # MSE per component
        loss_eqn = tf.reduce_mean(tf.square(preds[0] - y_tf[0]))
        loss_ini = tf.reduce_mean(tf.square(preds[1] - y_tf[1]))
        loss_bnd = tf.reduce_mean(tf.square(preds[2] - y_tf[2]))
        loss_total = loss_eqn + loss_ini + loss_bnd
        
        return {
            "loss_eqn": float(loss_eqn.numpy()),
            "loss_ini": float(loss_ini.numpy()),
            "loss_bnd": float(loss_bnd.numpy()),
            "loss_total": float(loss_total.numpy()),
        }
    
    # ========== Helper Function for Early Training ==========
    def train_and_get_loss(arch_layers, maxiter):
        """
        Builds a network with the given architecture, trains it for maxiter
        L-BFGS iterations, and returns the final loss and the trained PINN model.
        """
        network = Network.build(layers=arch_layers)
        pinn = PINN(network, nu).build()
        lbfgs = L_BFGS_B(
            model=pinn,
            x_train=x_train,
            y_train=y_train,
            maxiter=maxiter
        )
        result = lbfgs.fit()
        return result["final_loss"], pinn
    
    # ========== Adaptive Selection Loop (PDE-upweighted probe scoring) ==========
    os.makedirs('outputs', exist_ok=True)
    all_results = []
    
    for alpha in ALPHAS:
        for early_maxiter in PROBE_BUDGETS:
            print(f"\n{'='*60}")
            print(f"ALPHA: {alpha} | PROBE BUDGET: {early_maxiter} iterations")
            print(f"{'='*60}")
            
            # Early probing: train all architectures
            print("\n========== EARLY ARCHITECTURE PROBING ==========")
            early_components = {}  # Store component breakdowns for each candidate
            early_probe_scores = {}  # Store probe scores for selection
            
            for arch_name, arch_layers in ARCH_CANDIDATES.items():
                print(f"\n[EARLY-{arch_name.upper()}] Training architecture: {arch_layers}")
                early_loss, trained_pinn = train_and_get_loss(arch_layers, early_maxiter)
                
                # Compute loss component decomposition
                components = compute_loss_components(trained_pinn, x_train, y_train)
                early_components[arch_name] = components
                
                # Compute probe_score = alpha * loss_eqn + loss_ini + loss_bnd
                probe_score = alpha * components['loss_eqn'] + components['loss_ini'] + components['loss_bnd']
                early_probe_scores[arch_name] = probe_score
                
                print(f"[EARLY-{arch_name.upper()}] Components: eqn={components['loss_eqn']:.6e} "
                      f"ini={components['loss_ini']:.6e} bnd={components['loss_bnd']:.6e} "
                      f"total={components['loss_total']:.6e}")
                print(f"[EARLY-{arch_name.upper()}] Probe score (α={alpha}): {probe_score:.6e}")
            
            # Architecture selection (lowest probe_score, NOT optimizer's final_loss)
            best_arch_name = min(early_probe_scores, key=early_probe_scores.get)
            best_arch = ARCH_CANDIDATES[best_arch_name]
            
            print("\n========== ARCHITECTURE SELECTION ==========")
            for name in ["small", "medium", "large"]:
                comp = early_components[name]
                score = early_probe_scores[name]
                print(f"  {name}: probe_score={score:.6e} (eqn={comp['loss_eqn']:.6e}, "
                      f"ini={comp['loss_ini']:.6e}, bnd={comp['loss_bnd']:.6e})")
            print(f"\nSelected architecture: {best_arch_name} {best_arch} (min probe_score)")
            
            # Full training of selected architecture (rebuild from scratch)
            print("\n========== FINAL TRAINING ==========")
            print(f"Training selected architecture: {best_arch_name}")
            
            # Rebuild network from scratch (do not reuse weights)
            network = Network.build(layers=best_arch)
            network.summary()
            total_params = network.count_params()
            print(f"Architecture: {best_arch}")
            print(f"Total parameters: {total_params}")
            
            # Rebuild PINN from scratch
            pinn = PINN(network, nu).build()
            
            lbfgs = L_BFGS_B(
                model=pinn,
                x_train=x_train,
                y_train=y_train,
                maxiter=FULL_MAXITER
            )
            
            final_result = lbfgs.fit()
            final_loss = final_result["final_loss"]
            final_nit = final_result["nit"]
            
            # Compute final component breakdown
            final_components = compute_loss_components(pinn, x_train, y_train)
            
            print(f"\nFinal selected model loss: {final_loss:.6e}")
            print(f"Iterations used: {final_nit}")
            print(f"Final components: eqn={final_components['loss_eqn']:.6e} "
                  f"ini={final_components['loss_ini']:.6e} "
                  f"bnd={final_components['loss_bnd']:.6e} "
                  f"total={final_components['loss_total']:.6e}")
            
            # Generate plot
            t_flat = np.linspace(0, 1, num_test_samples)
            x_flat = np.linspace(-1, 1, num_test_samples)
            t, x = np.meshgrid(t_flat, x_flat)
            tx = np.stack([t.flatten(), x.flatten()], axis=-1)
            u = network.predict(tx, batch_size=num_test_samples)
            u = u.reshape(t.shape)

            fig = plt.figure(figsize=(7,4))
            gs = GridSpec(2, 3)
            plt.subplot(gs[0, :])
            plt.pcolormesh(t, x, u, cmap='rainbow')
            plt.xlabel('t')
            plt.ylabel('x')
            cbar = plt.colorbar(pad=0.05, aspect=10)
            cbar.set_label('u(t,x)')
            cbar.mappable.set_clim(-1, 1)
            # plot u(t=const, x) cross-sections
            t_cross_sections = [0.25, 0.5, 0.75]
            for i, t_cs in enumerate(t_cross_sections):
                plt.subplot(gs[1, i])
                tx = np.stack([np.full(t_flat.shape, t_cs), x_flat], axis=-1)
                u = network.predict(tx, batch_size=num_test_samples)
                plt.plot(x_flat, u)
                plt.title('t={}'.format(t_cs))
                plt.xlabel('x')
                plt.ylabel('u(t,x)')
            plt.tight_layout()
            
            # Save plot
            plot_path = f'outputs/weighted_alpha_{alpha}_probe_{early_maxiter}_selected_{best_arch_name}.png'
            plt.savefig(plot_path, dpi=150, bbox_inches='tight')
            plt.close()  # Close figure to free memory
            print(f"Plot saved to: {plot_path}")
            
            # Save log file
            log_path = f'outputs/weighted_alpha_{alpha}_probe_{early_maxiter}_selected_{best_arch_name}.txt'
            with open(log_path, 'w') as f:
                f.write("Experiment: PDE-upweighted adaptive selection (fixed seed)\n")
                f.write(f"Seed: {SEED}\n")
                f.write(f"Alpha (PDE weight): {alpha}\n")
                f.write(f"Early probe budget: {early_maxiter}\n\n")
                
                f.write("EARLY PROBE LOSS COMPONENTS AND SCORES\n")
                for name in ["small", "medium", "large"]:
                    comp = early_components[name]
                    score = early_probe_scores[name]
                    f.write(f"{name:6s} : eqn={comp['loss_eqn']:.6e} "
                           f"ini={comp['loss_ini']:.6e} bnd={comp['loss_bnd']:.6e} "
                           f"total={comp['loss_total']:.6e} probe_score={score:.6e}\n")
                
                f.write(f"\nSelected architecture: {best_arch_name} {best_arch}\n")
                f.write(f"Final loss after full training: {final_loss:.6e}\n")
                f.write(f"Final loss components: eqn={final_components['loss_eqn']:.6e} "
                       f"ini={final_components['loss_ini']:.6e} "
                       f"bnd={final_components['loss_bnd']:.6e} "
                       f"total={final_components['loss_total']:.6e}\n")
                f.write(f"Iterations used: {final_nit}\n")
                f.write(f"Parameter count: {total_params}\n")
            print(f"Log saved to: {log_path}")
            
            # Store results for summary
            all_results.append({
                "alpha": alpha,
                "early_maxiter": early_maxiter,
                "early_components": early_components,  # Component breakdowns for all candidates
                "early_probe_scores": early_probe_scores,  # Probe scores for all candidates
                "selected_name": best_arch_name,
                "selected_arch": best_arch,
                "final_loss": final_loss,
                "final_nit": final_nit,
                "final_components": final_components,  # Final component breakdown
                "params": total_params
            })
    
    # ========== Print Summary ==========
    print(f"\n{'='*60}")
    print("PDE-Upweighted Adaptive Selection Summary:")
    print(f"{'='*60}")
    for r in all_results:
        print(f"α={r['alpha']:2d}, Probe {r['early_maxiter']:3d} → selected {r['selected_name']:6s} → final loss {r['final_loss']:.6e}")
    print(f"{'='*60}\n")
    
    # ========== Generate CSV Summary ==========
    if len(all_results) > 0:
        summary_path = 'outputs/adaptive_weighted_probe_summary.csv'
        with open(summary_path, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header
            writer.writerow([
                'alpha',
                'probe_budget',
                'selected_arch',
                'early_eqn_small',
                'early_ini_small',
                'early_bnd_small',
                'early_score_small',
                'early_eqn_medium',
                'early_ini_medium',
                'early_bnd_medium',
                'early_score_medium',
                'early_eqn_large',
                'early_ini_large',
                'early_bnd_large',
                'early_score_large',
                'final_loss_total',
                'final_eqn',
                'final_ini',
                'final_bnd',
                'final_iterations',
                'parameter_count'
            ])
            # Data rows
            for r in all_results:
                early_comp = r['early_components']
                early_scores = r['early_probe_scores']
                final_comp = r['final_components']
                writer.writerow([
                    r['alpha'],
                    r['early_maxiter'],
                    r['selected_name'],
                    early_comp['small']['loss_eqn'],
                    early_comp['small']['loss_ini'],
                    early_comp['small']['loss_bnd'],
                    early_scores['small'],
                    early_comp['medium']['loss_eqn'],
                    early_comp['medium']['loss_ini'],
                    early_comp['medium']['loss_bnd'],
                    early_scores['medium'],
                    early_comp['large']['loss_eqn'],
                    early_comp['large']['loss_ini'],
                    early_comp['large']['loss_bnd'],
                    early_scores['large'],
                    r['final_loss'],
                    final_comp['loss_eqn'],
                    final_comp['loss_ini'],
                    final_comp['loss_bnd'],
                    r['final_nit'],
                    r['params']
                ])
        
        print(f"CSV summary saved to: {summary_path}\n")
    
    # ========== Spearman Correlation Analysis ==========
    print(f"\n{'='*60}")
    print("COMPUTING SPEARMAN CORRELATION")
    print("Training all architectures for each (alpha, probe_budget) to get final PDE losses")
    print(f"{'='*60}\n")
    
    spearman_results = []
    
    for alpha in ALPHAS:
        for early_maxiter in PROBE_BUDGETS:
            print(f"\n{'='*60}")
            print(f"SPEARMAN CORRELATION: α={alpha}, Probe Budget={early_maxiter}")
            print(f"{'='*60}")
            
            # Get early PDE losses for all architectures from the results
            # Find the corresponding result
            early_pde_losses = {}
            final_pde_losses = {}
            
            for r in all_results:
                if r['alpha'] == alpha and r['early_maxiter'] == early_maxiter:
                    # Extract early PDE losses
                    for arch_name in ["small", "medium", "large"]:
                        early_pde_losses[arch_name] = r['early_components'][arch_name]['loss_eqn']
                    
                    # We already have final PDE for selected architecture
                    selected = r['selected_name']
                    final_pde_losses[selected] = r['final_components']['loss_eqn']
                    break
            
            # Train remaining architectures to get final PDE losses
            print("\n========== FULL TRAINING ALL ARCHITECTURES FOR CORRELATION ==========")
            for arch_name, arch_layers in ARCH_CANDIDATES.items():
                if arch_name not in final_pde_losses:
                    print(f"\n[FULL-{arch_name.upper()}] Training architecture: {arch_layers} for correlation")
                    
                    # Rebuild network from scratch
                    network_corr = Network.build(layers=arch_layers)
                    pinn_corr = PINN(network_corr, nu).build()
                    
                    lbfgs_corr = L_BFGS_B(
                        model=pinn_corr,
                        x_train=x_train,
                        y_train=y_train,
                        maxiter=FULL_MAXITER
                    )
                    
                    final_result_corr = lbfgs_corr.fit()
                    
                    # Compute final component breakdown
                    final_comp_corr = compute_loss_components(pinn_corr, x_train, y_train)
                    final_pde_losses[arch_name] = final_comp_corr['loss_eqn']
                    
                    print(f"[FULL-{arch_name.upper()}] Final PDE loss: {final_comp_corr['loss_eqn']:.6e}")
            
            # Now compute Spearman correlation
            early_list = []
            final_list = []
            
            for arch_name in ["small", "medium", "large"]:
                early_list.append(early_pde_losses[arch_name])
                final_list.append(final_pde_losses[arch_name])
            
            # Compute Spearman rank correlation
            rho, p_value = spearmanr(early_list, final_list)
            
            print(f"\n========== CORRELATION RESULTS ==========")
            print(f"Early PDE losses:")
            for arch_name in ["small", "medium", "large"]:
                print(f"  {arch_name:6s}: {early_pde_losses[arch_name]:.6e}")
            print(f"Final PDE losses:")
            for arch_name in ["small", "medium", "large"]:
                print(f"  {arch_name:6s}: {final_pde_losses[arch_name]:.6e}")
            print(f"\nSpearman ρ: {rho:.6f}")
            print(f"p-value: {p_value:.6e}")
            
            spearman_results.append({
                "alpha": alpha,
                "probe_budget": early_maxiter,
                "spearman_rho": rho,
                "p_value": p_value,
                "early_pde_small": early_pde_losses["small"],
                "early_pde_medium": early_pde_losses["medium"],
                "early_pde_large": early_pde_losses["large"],
                "final_pde_small": final_pde_losses["small"],
                "final_pde_medium": final_pde_losses["medium"],
                "final_pde_large": final_pde_losses["large"]
            })
    
    # ========== Save Spearman Correlation CSV ==========
    if len(spearman_results) > 0:
        spearman_path = 'outputs/spearman_pde_correlation.csv'
        with open(spearman_path, 'w', newline='') as f:
            writer = csv.writer(f)
            # Header
            writer.writerow([
                'alpha',
                'probe_budget',
                'spearman_rho',
                'p_value',
                'early_pde_small',
                'early_pde_medium',
                'early_pde_large',
                'final_pde_small',
                'final_pde_medium',
                'final_pde_large'
            ])
            # Data rows
            for r in spearman_results:
                writer.writerow([
                    r['alpha'],
                    r['probe_budget'],
                    r['spearman_rho'],
                    r['p_value'],
                    r['early_pde_small'],
                    r['early_pde_medium'],
                    r['early_pde_large'],
                    r['final_pde_small'],
                    r['final_pde_medium'],
                    r['final_pde_large']
                ])
        
        print(f"\n{'='*60}")
        print("SPEARMAN CORRELATION SUMMARY")
        print(f"{'='*60}")
        print(f"{'Alpha':>6s} {'Probe':>6s} {'Spearman ρ':>12s} {'p-value':>12s}")
        print(f"{'-'*60}")
        for r in spearman_results:
            print(f"{r['alpha']:6d} {r['probe_budget']:6d} {r['spearman_rho']:12.6f} {r['p_value']:12.6e}")
        print(f"{'='*60}")
        print(f"\nSpearman correlation CSV saved to: {spearman_path}\n")
        
        # ========== Generate Visualization Charts ==========
        print("Generating visualization charts...")
        
        # Chart 1: Spearman ρ vs Alpha for each probe budget
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Spearman ρ by alpha and probe budget
        ax1 = axes[0]
        for probe in PROBE_BUDGETS:
            alphas_plot = []
            rhos_plot = []
            for r in spearman_results:
                if r['probe_budget'] == probe:
                    alphas_plot.append(r['alpha'])
                    rhos_plot.append(r['spearman_rho'])
            ax1.plot(alphas_plot, rhos_plot, 'o-', label=f'Probe={probe}', linewidth=2, markersize=8)
        
        ax1.set_xlabel('Alpha (PDE Weight)', fontsize=12)
        ax1.set_ylabel('Spearman ρ', fontsize=12)
        ax1.set_title('Spearman Correlation vs Alpha', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Plot 2: Early vs Final PDE losses scatter (one for each alpha)
        ax2 = axes[1]
        colors = ['blue', 'green', 'red']
        markers = ['o', 's', '^']
        
        for i, alpha in enumerate(ALPHAS):
            # Collect all early and final PDE losses across probe budgets for this alpha
            early_all = []
            final_all = []
            for r in spearman_results:
                if r['alpha'] == alpha:
                    early_all.extend([r['early_pde_small'], r['early_pde_medium'], r['early_pde_large']])
                    final_all.extend([r['final_pde_small'], r['final_pde_medium'], r['final_pde_large']])
            
            if early_all:
                ax2.scatter(early_all, final_all, c=colors[i], marker=markers[i], 
                           label=f'α={alpha}', alpha=0.6, s=100)
        
        ax2.set_xlabel('Early PDE Loss (log scale)', fontsize=12)
        ax2.set_ylabel('Final PDE Loss (log scale)', fontsize=12)
        ax2.set_title('Early vs Final PDE Loss Correlation', fontsize=13, fontweight='bold')
        ax2.set_xscale('log')
        ax2.set_yscale('log')
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        corr_plot_path = 'outputs/spearman_correlation_charts.png'
        plt.savefig(corr_plot_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Correlation charts saved to: {corr_plot_path}\n")
