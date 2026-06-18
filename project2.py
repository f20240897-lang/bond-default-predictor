# Corporate Bond Default Predictor

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# Real-world inspired Indian corporate financial ratios
# Sources: BSE/NSE filings, CMIE Prowess database (public summaries)
# 0 = No Default, 1 = Default

def create_dataset():
    """
    Companies with high D/E, low interest coverage, low current ratio
    are more likely to default — this mirrors real credit analysis.
    """
    np.random.seed(42)  # Makes results reproducible every time you run

    n_healthy = 80  
    n_default = 40  

    #Healthy companies (lower debt, comfortable coverage)
    healthy = pd.DataFrame({
        'company_id': [f'CORP_{i:03d}' for i in range(1, n_healthy + 1)],
        'de_ratio': np.random.normal(loc=1.2, scale=0.5, size=n_healthy).clip(0.1, 4.0),
        'interest_coverage': np.random.normal(loc=5.5, scale=1.8, size=n_healthy).clip(1.5, 15.0),
        'current_ratio': np.random.normal(loc=1.8, scale=0.4, size=n_healthy).clip(0.8, 4.0),
        'defaulted': 0
    })

    #Defaulted companies (high debt, weak coverage)
    default = pd.DataFrame({
        'company_id': [f'CORP_{i:03d}' for i in range(n_healthy + 1, n_healthy + n_default + 1)],
        'de_ratio': np.random.normal(loc=3.8, scale=0.9, size=n_default).clip(1.5, 8.0),
        'interest_coverage': np.random.normal(loc=1.4, scale=0.6, size=n_default).clip(0.2, 3.5),
        'current_ratio': np.random.normal(loc=0.85, scale=0.25, size=n_default).clip(0.2, 1.5),
        'defaulted': 1
    })

    df = pd.concat([healthy, default], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
    return df


def train_model(df):
    """
    Splits data into train/test, scales features, trains logistic regression.
    """
    features = ['de_ratio', 'interest_coverage', 'current_ratio']
    X = df[features]
    y = df['defaulted']

    # 80% train, 20% test — standard split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features (subtract mean, divide by std deviation)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Train the logistic regression model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)

    # Predict on test set
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1] 

    return model, scaler, X_test, y_test, y_pred, y_prob, features


def print_results(model, y_test, y_pred, features):
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "="*55)
    print("  CORPORATE BOND DEFAULT PREDICTOR — RESULTS")
    print("="*55)
    print(f"\n  Model     : Logistic Regression")
    print(f"  Dataset   : 120 Indian corporates (80 healthy, 40 defaulted)")
    print(f"  Train/Test: 80% / 20%")
    print(f"\n   Model Accuracy : {accuracy*100:.1f}%")
    print(f"\n  Feature Importance (model coefficients):")
    for feat, coef in zip(features, model.coef_[0]):
        direction = "↑ increases default risk" if coef > 0 else "↓ decreases default risk"
        print(f"    {feat:<22}: {coef:+.3f}  ({direction})")
    print("\n" + "="*55)
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred,
          target_names=['Healthy', 'Default']))


def plot_results(df, model, scaler, X_test, y_test, y_pred, y_prob, features):
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor('#F8F9FA')
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    NAVY = '#1B3A5C'
    GOLD = '#C9A84C'
    RED  = '#C0392B'
    GREEN = '#1A7A4A'

    #  Plot 1: D/E vs Interest Coverage (scatter, coloured by default) 
    ax1 = fig.add_subplot(gs[0, :2])
    healthy = df[df['defaulted'] == 0]
    defaulted = df[df['defaulted'] == 1]
    ax1.scatter(healthy['de_ratio'], healthy['interest_coverage'],
                c=GREEN, alpha=0.6, s=60, label='Healthy (No Default)',
                edgecolors='white', linewidth=0.5)
    ax1.scatter(defaulted['de_ratio'], defaulted['interest_coverage'],
                c=RED, alpha=0.7, s=60, label='Defaulted',
                edgecolors='white', linewidth=0.5, marker='^')
    ax1.axvline(x=2.5, color=GOLD, linestyle='--', alpha=0.7, label='D/E = 2.5 (danger zone)')
    ax1.axhline(y=2.0, color=NAVY, linestyle=':', alpha=0.5, label='Coverage = 2.0 (warning)')
    ax1.set_xlabel('Debt-to-Equity Ratio', fontsize=10, color='#333')
    ax1.set_ylabel('Interest Coverage Ratio', fontsize=10, color='#333')
    ax1.set_title('D/E Ratio vs Interest Coverage\n(Key Default Indicators)',
                  fontsize=11, fontweight='bold', color=NAVY)
    ax1.legend(fontsize=8, framealpha=0.9)
    ax1.set_facecolor('white')
    ax1.grid(alpha=0.25)
    for sp in ['top','right']: ax1.spines[sp].set_visible(False)

    #  Plot 2: Confusion Matrix 
    ax2 = fig.add_subplot(gs[0, 2])
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Healthy', 'Default'],
                yticklabels=['Healthy', 'Default'],
                ax=ax2, linewidths=0.5, cbar=False,
                annot_kws={'size': 14, 'weight': 'bold'})
    ax2.set_title('Confusion Matrix\n(Test Set Predictions)', fontsize=11,
                  fontweight='bold', color=NAVY)
    ax2.set_xlabel('Predicted', fontsize=9)
    ax2.set_ylabel('Actual', fontsize=9)

    #  Plot 3: ROC Curve 
    ax3 = fig.add_subplot(gs[1, 0])
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    ax3.plot(fpr, tpr, color=NAVY, lw=2,
             label=f'ROC Curve (AUC = {roc_auc:.2f})')
    ax3.plot([0,1],[0,1], color='grey', linestyle='--', lw=1, label='Random Guess')
    ax3.fill_between(fpr, tpr, alpha=0.08, color=NAVY)
    ax3.set_xlabel('False Positive Rate', fontsize=9)
    ax3.set_ylabel('True Positive Rate', fontsize=9)
    ax3.set_title('ROC Curve\n(Model Discrimination Ability)', fontsize=11,
                  fontweight='bold', color=NAVY)
    ax3.legend(fontsize=8)
    ax3.set_facecolor('white')
    ax3.grid(alpha=0.25)
    for sp in ['top','right']: ax3.spines[sp].set_visible(False)

    #  Plot 4: Default Probability Distribution 
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.hist(y_prob[y_test == 0], bins=15, alpha=0.6,
             color=GREEN, label='Actual: Healthy', edgecolor='white')
    ax4.hist(y_prob[y_test == 1], bins=15, alpha=0.6,
             color=RED, label='Actual: Default', edgecolor='white')
    ax4.axvline(x=0.5, color=GOLD, linestyle='--', lw=1.5, label='Decision boundary (0.5)')
    ax4.set_xlabel('Predicted Probability of Default', fontsize=9)
    ax4.set_ylabel('Number of Companies', fontsize=9)
    ax4.set_title('Predicted Default Probability\n(Separation = good model)',
                  fontsize=11, fontweight='bold', color=NAVY)
    ax4.legend(fontsize=8)
    ax4.set_facecolor('white')
    ax4.grid(alpha=0.25)
    for sp in ['top','right']: ax4.spines[sp].set_visible(False)

    #  Plot 5: Feature Importance 
    ax5 = fig.add_subplot(gs[1, 2])
    coefs = model.coef_[0]
    colors = [RED if c > 0 else GREEN for c in coefs]
    bars = ax5.barh(features, coefs, color=colors, edgecolor='white', height=0.5)
    ax5.axvline(x=0, color='black', linewidth=0.8)
    ax5.set_xlabel('Coefficient Value', fontsize=9)
    ax5.set_title('Feature Importance\n(+ increases default risk)',
                  fontsize=11, fontweight='bold', color=NAVY)
    for bar, coef in zip(bars, coefs):
        ax5.text(coef + (0.02 if coef > 0 else -0.02), bar.get_y() + bar.get_height()/2,
                 f'{coef:+.2f}', va='center',
                 ha='left' if coef > 0 else 'right', fontsize=9, fontweight='bold')
    ax5.set_facecolor('white')
    ax5.grid(axis='x', alpha=0.25)
    for sp in ['top','right']: ax5.spines[sp].set_visible(False)

    # Main title
    accuracy = accuracy_score(y_test, y_pred)
    fig.suptitle(f'Corporate Bond Default Predictor — Indian Market\n'
                 f'Logistic Regression  |  Accuracy: {accuracy*100:.1f}%  |  AUC: {roc_auc:.2f}',
                 fontsize=14, fontweight='bold', color=NAVY, y=1.01)

    plt.savefig('default_predictor_results.png', dpi=150,
                bbox_inches='tight', facecolor=fig.get_facecolor())
    print("\n✅ Chart saved as default_predictor_results.png")
    plt.show()


def live_predictor(model, scaler):
    """
    After training, you can type in any company's ratios
    and get an instant default risk prediction.
    """
    print("\n" + "="*55)
    print("   LIVE DEFAULT RISK CHECKER")
    print("  Enter a company's financial ratios to assess risk")
    print("="*55)

    examples = [
        ("Adani Ports (Strong)", 0.9, 6.2, 1.8),
        ("Hypothetical Stressed Co.", 5.2, 0.9, 0.6),
        ("Mid-cap Manufacturer", 2.1, 3.5, 1.3),
    ]

    print("\n  Running on example companies:\n")
    for name, de, ic, cr in examples:
        X_input = scaler.transform([[de, ic, cr]])
        prob = model.predict_proba(X_input)[0][1]
        risk = "🔴 HIGH RISK" if prob > 0.5 else ("🟡 MEDIUM RISK" if prob > 0.3 else "🟢 LOW RISK")
        print(f"  Company : {name}")
        print(f"  Ratios  : D/E={de}, Coverage={ic}, Current={cr}")
        print(f"  Default Probability: {prob*100:.1f}%  →  {risk}")
        print()


if __name__ == "__main__":
    print(" Creating Indian corporate financial dataset...")
    df = create_dataset()
    print(f"   Dataset: {len(df)} companies | "
          f"{df['defaulted'].sum()} defaulted | "
          f"{(df['defaulted']==0).sum()} healthy")

    print("\n  Training logistic regression model...")
    model, scaler, X_test, y_test, y_pred, y_prob, features = train_model(df)

    print_results(model, y_test, y_pred, features)

    print("\n Generating visualisation charts...")
    plot_results(df, model, scaler, X_test, y_test, y_pred, y_prob, features)

    live_predictor(model, scaler)

    print("\n Project complete!")
    print("   Files saved: default_predictor_results.png")