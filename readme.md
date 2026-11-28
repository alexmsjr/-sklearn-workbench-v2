# sklearn-workbench

Trabalho de Inteligência Artificial II. A proposta era montar um Weka próprio:
em vez de escrever um script novo a cada experimento, ter uma tela onde eu aponto
a base, escolho o método, defino a divisão de treino e teste e leio as métricas.
Por baixo é tudo scikit-learn; o que eu construí foi a bancada em volta dele.

Feito por Alexandre Marciano e Davi de Castro.

## O que ele faz

- Classificação e regressão, cada uma na sua aba.
- Carrega a base pelo seletor de arquivos do sistema.
- Executa um método ou todos de uma vez, e guarda o histórico das execuções —
  clicar numa linha antiga traz o resultado de volta sem treinar de novo.
- Mostra a base carregada numa aba separada, para conferir o que entrou.
- Os hiperparâmetros vêm de arquivo de texto, não do código.

## Os parâmetros ficam em arquivo

Essa foi a parte que mais mudou como eu trabalho. Cada método lê os
hiperparâmetros de um `.txt` no formato INI, lido de novo a cada execução:

```ini
[MLP]
hidden_layer_sizes = (125,)
activation = logistic
alpha = 0.01
max_iter = 100000
```

Dá para editar com o programa aberto e o valor novo já vale no próximo Executar.
São dois arquivos por tipo de problema:

| arquivo | o que é |
|---|---|
| `config_cl.txt` / `config_reg.txt` | os meus valores. É o que o botão **Modificar Parâmetros** abre no Bloco de Notas |
| `config_cl_padrao.txt` / `config_reg_padrao.txt` | os valores padrão do scikit-learn, gerados do `get_params()`. Não edito |

O botão **Parâmetros Padrão** alterna entre os dois, então dá para comparar o meu
ajuste com a biblioteca crua sem apagar nada.

## A base de dados

CSV sem cabeçalho

Para classificação: os atributos numéricos nas primeiras colunas e a última coluna
com a classe.

```
30,140,85,7,98,70,high_risk
35,120,60,6.1,98,76,low_risk
```

Dataset Classificação (Classificação de risco de gravides): https://archive.ics.uci.edu/dataset/863/maternal+health+risk 

Para regressão: as váriaveis categoricas em texto são convertidas em colunas binárias (isso aumenta a quantidade de atributos)
e também descarta a primeira coluna pois no nosso dateset essa coluna se refere a um ID e não interfere no calculo. Caso não tenha necessidade 
de remover a primeira coluna é necessário alterar isso na linha 45 do arquivo ml_reg_sk.py, na função ler_arquivo. O target é o ultima coluna da tabela.

```
GRRES14DEL01,37,4.3,27.16185,78.040165,27.20185,78.080165,'Snack ','motorcycle ',36
CHENRES13DEL03,29,5.0,13.027018,80.254791,13.117018,80.344791,'Buffet ','scooter ',24
```

Dataset Regressão (Tempo de entrega de comida): https://www.openml.org/search?type=data&status=active&qualities.NumberOfClasses=lte_1&qualities.NumberOfInstances=between_1000_10000&sort=runs&id=46928

## Como rodar

```
O código não roda nas versões mais recentes do Python devido a biblioteca PySide6.
É necessário ter Python 3.11 ou 3.12 intalado (Recomendo usar a versão 3.12.2 onde todos os teste foram feitos)

1. Crie uma venv na vesão 3.12

py -3.12 -m venv .venv

2. Ative a venv

.venv\Scripts\activate.bat

3. Baixe as bibliotecas

pip install -r requirements.txt

4. Rode o arquivo main

python main.py

```
O `scikit-learn` está travado na 1.7.2 de propósito — o motivo está comentado no
`requirements.txt`.

Os métodos também rodam sozinhos no terminal, sem abrir janela:

```
python ml_clas_sk.py
python runner.py <base> [pct_teste]
```


## Os arquivos

| arquivo | o que é |
|---|---|
| `ml_clas_sk.py` | os métodos de classificação |
| `ml_reg_sk.py` | os métodos de regressão |
| `main.py` | a interface, em PySide6 |
| `runner.py` | a ponte entre as duas; é a única parte que encosta nos arquivos de ML |
| `style.qss` | o visual — mexer aqui não exige tocar no `main.py` |
| `fontes/` | Source Serif 4 embutida (licença SIL OFL), carregada por código, para a interface sair igual em qualquer máquina |
| `requirements.txt` | Bibliotecas necessárias para rodar o código 
| `config_cl.txt` / `config_reg.txt` | Arquivos com parâmetros que podemos mudar manualmente.  
| `config_cl_padrao.txt` / `config_reg_padrao.txt` | Arquivos com parâmetros padrão. 

