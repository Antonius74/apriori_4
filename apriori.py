import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import KBinsDiscretizer, LabelEncoder
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# Caricamento dataset Titanic da OpenML
def carica_dati():
    dataset = fetch_openml(name='titanic', version=1, as_frame=True)
    df = dataset.frame
    
    # Selezione colonne rilevanti per association rules
    colonne_selezionate = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'embarked', 'survived']
    df = df[colonne_selezionate].copy()
    
    # Rimozione righe con valori mancanti
    df = df.dropna()
    
    return df

# Preprocessing dei dati per Apriori
def preprocessa_dati(df):
    df_processed = df.copy()
    
    # Discretizzazione delle variabili numeriche
    discretizer = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='quantile')
    df_processed['age'] = discretizer.fit_transform(df_processed[['age']]).astype(int)
    df_processed['sibsp'] = discretizer.fit_transform(df_processed[['sibsp']]).astype(int)
    df_processed['parch'] = discretizer.fit_transform(df_processed[['parch']]).astype(int)
    
    # Encoding delle variabili categoriche
    le = LabelEncoder()
    df_processed['sex'] = le.fit_transform(df_processed['sex'])
    df_processed['embarked'] = le.fit_transform(df_processed['embarked'])
    df_processed['pclass'] = df_processed['pclass'].astype(int)
    df_processed['survived'] = df_processed['survived'].astype(int)
    
    return df_processed

# Conversione in transazioni per Apriori
def crea_transazioni(df):
    transazioni = []
    
    for _, riga in df.iterrows():
        transazione = []
        
        # Aggiunta attributi con valori discretizzati
        for colonna in df.columns:
            valore = riga[colonna]
            if colonna == 'age':
                if valore == 0: transazione.append('age_young')
                elif valore == 1: transazione.append('age_adult')
                else: transazione.append('age_old')
            elif colonna == 'sibsp':
                if valore == 0: transazione.append('sibsp_low')
                elif valore == 1: transazione.append('sibsp_medium')
                else: transazione.append('sibsp_high')
            elif colonna == 'parch':
                if valore == 0: transazione.append('parch_low')
                elif valore == 1: transazione.append('parch_medium')
                else: transazione.append('parch_high')
            elif colonna == 'pclass':
                transazione.append(f'class_{valore}')
            elif colonna == 'sex':
                transazione.append('female' if valore == 0 else 'male')
            elif colonna == 'embarked':
                if valore == 0: transazione.append('embarked_C')
                elif valore == 1: transazione.append('embarked_Q')
                else: transazione.append('embarked_S')
            elif colonna == 'survived':
                transazione.append('survived_yes' if valore == 1 else 'survived_no')
        
        transazioni.append(transazione)
    
    return transazioni

# Applicazione algoritmo Apriori
def applica_apriori(transazioni, min_support=0.1):
    te = TransactionEncoder()
    te_ary = te.fit(transazioni).transform(transazioni)
    df_transazioni = pd.DataFrame(te_ary, columns=te.columns_)
    
    itemset_frequenti = apriori(df_transazioni, min_support=min_support, use_colnames=True)
    
    return itemset_frequenti, df_transazioni

# Generazione regole di associazione
def genera_regole(itemset_frequenti, df_transazioni, metric='confidence', min_threshold=0.7):
    regole = association_rules(itemset_frequenti, metric=metric, min_threshold=min_threshold)
    regole = regole.sort_values(by=['confidence', 'support'], ascending=[False, False])
    
    return regole

# Valutazione del modello
def valutazione_regole(regole):
    print("Metriche delle regole di associazione:")
    print(f"Numero totale di regole: {len(regole)}")
    print(f"Confidence media: {regole['confidence'].mean():.3f}")
    print(f"Supporto medio: {regole['support'].mean():.3f}")
    print(f"Lift medio: {regole['lift'].mean():.3f}")
    print(f"Regola con confidence più alta: {regole['confidence'].max():.3f}")
    print(f"Regola con lift più alto: {regole['lift'].max():.3f}")

# Esempio di regole significative
def stampa_regole_significative(regole, top_n=10):
    print(f"\nTop {top_n} regole per confidence:")
    print(regole[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(top_n))

# Split dei dati in train e test
def split_dati(df):
    X_train, X_test = train_test_split(df, test_size=0.3, random_state=42)
    return X_train, X_test

if __name__ == "__main__":
    # Caricamento e preparazione dati
    df_originale = carica_dati()
    df_preprocessato = preprocessa_dati(df_originale)
    
    # Split train-test
    train_set, test_set = split_dati(df_preprocessato)
    
    # Applicazione Apriori sul training set
    transazioni_train = crea_transazioni(train_set)
    itemset_freq, df_trans_train = applica_apriori(transazioni_train, min_support=0.15)
    
    # Generazione regole
    regole_associazione = genera_regole(itemset_freq, df_trans_train, min_threshold=0.8)
    
    # Valutazione sul training set
    valutazione_regole(regole_associazione)
    stampa_regole_significative(regole_associazione)
    
    # Validazione sul test set
    transazioni_test = crea_transazioni(test_set)
    itemset_freq_test, df_trans_test = applica_apriori(transazioni_test, min_support=0.15)
    regole_test = genera_regole(itemset_freq_test, df_trans_test, min_threshold=0.8)
    
    print("\nValidazione sul test set:")
    valutazione_regole(regole_test)