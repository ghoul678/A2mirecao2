# Grupo 1 · Classificação de resultados entre seleções

Esta pasta tem três partes:

- `notebook/`: o notebook do grupo já executado, com todas as saídas. Em `resultados_grupo1/` ficam o modelo treinado, as métricas, a matriz de confusão e o dataset gerado.
- `site/`: o simulador. São só `index.html` e `app.py`, mais o modelo e o estado das seleções que o notebook exporta.
- `docker-compose.yml`: faz o build da imagem do simulador e sobe o site.

## Subir o simulador

```bash
docker compose up --build
```

Depois abra http://localhost:8000.

Sem Docker, dá para rodar assim:

```bash
cd site
pip install flask joblib pandas==3.0.5 numpy==2.5.3 scikit-learn==1.9.1
python app.py
```

O simulador tem três abas:

- **Partida:** escolha duas seleções, o local e o tipo de jogo. O site mostra a chance de vitória de cada uma e de empate.
- **Torneio:** monte um torneio de 4, 8, 16 ou 32 seleções, com grupos e mata-mata ou só mata-mata, e escolha a sede. Há atalhos para os grupos reais da Copa 2022 e da Copa América 2024. O site prevê cada jogo, monta as chaves, aponta o campeão e calcula a chance de cada seleção chegar a cada fase, simulando o torneio milhares de vezes.
- **Sobre o modelo:** explica como o simulador decide.

## Treinar de novo no Colab

1. Rode o notebook inteiro.
2. Copie `modelo.joblib` e `estado_selecoes.json` de `resultados_grupo1/` para `site/`.
3. No `docker-compose.yml`, troque as versões pelas do novo `ambiente.json`. Um modelo salvo com uma versão do scikit-learn deve ser carregado com essa mesma versão.

## Verificação do notebook

**O que está certo:**

- O notebook roda do início ao fim sem erros, em cerca de 45 segundos.
- As contagens batem com a proposta: 22.110 partidas no total, 17.963 de 2000 a 2019 e 4.147 de 2020 a 2024.
- Não há vazamento de dados:
  - o ranking usado é sempre de uma divulgação anterior ao jogo (o próprio notebook confere isso com `assert`);
  - a forma e os confrontos só contam jogos de dias anteriores;
  - população e PIB são do ano anterior;
  - a validação é temporal, e o pré-processamento fica dentro do pipeline;
  - 2020 a 2024 só entram na avaliação final.
- Comparei o dataset linha a linha com o da proposta (`montar_dataset.py`). As 22.110 partidas são as mesmas e as colunas batem, com duas exceções:
  - **Bug corrigido:** a base do ranking alterna os nomes "St. Vincent and the Grenadines" e "St. Vincent / Grenadines". A regex do notebook troca "St." por "Saint" antes de aplicar o dicionário, então a segunda grafia nunca era reconhecida. Por isso, 46 partidas (8 delas no teste) usavam o ranking de maio de 2007. Acrescentei a grafia que faltava (célula 6).
  - **Diferença que favorece o notebook:** seis linhas mudam quando uma seleção jogou duas vezes no mesmo dia. O notebook não usa o jogo do mesmo dia no histórico, e isso está correto.

**Depois da correção:**

- A Random Forest com `class_weight="balanced"` venceu a validação, com F1 macro médio de 0,507.
- No teste de 2020 a 2024, ela teve 57,1% de acurácia e F1 macro de 0,521. A referência, que sempre aposta na vitória do mandante, acerta 47,5%.
- Dos 972 empates reais, o modelo reconheceu 251.

**Acrescentado:** a seção 8, que exporta o estado de cada seleção para o simulador (`estado_selecoes.json`) e mostra exemplos de previsão.

**Pontos de atenção:**

- **Diferença em relação à proposta:** o notebook usa 4 bases e 25 colunas. A versão atual da proposta cita 6 bases e 34 colunas, com altitude (GeoNames) e o tempo no dia do jogo (NASA POWER). O grupo precisa decidir entre incluir altitude e clima no notebook (o Colab consegue acessar a API da NASA) ou ajustar a proposta para as 4 bases.
- **Versões:** a execução que está nesta pasta usou Python 3.13 e scikit-learn 1.9.1. No Colab as versões podem ser outras, e os números podem variar um pouco.

## Por que o simulador não usa escalações

As bases descrevem seleções, não jogadores. Não há escalações, convocações nem lesões, e o modelo nunca viu esse tipo de dado. Escolher jogadores não mudaria nenhuma previsão, então o simulador usa o que o modelo aprendeu: quais seleções jogam, onde jogam e em que tipo de torneio.
