"""Gera data/chat3.txt: história, matemática, conhecimentos gerais,
livros/autores (nos dois sentidos) e escrita casual (sem acento, gírias).
Mistura com parte de data/chat2.txt para a IA não esquecer o que já sabia.

Uso: python data/make_chat3.py
"""
import json
import os
import random
import unicodedata

random.seed(3)
AQUI = os.path.dirname(os.path.abspath(__file__))
VOCAB = set(json.load(open(os.path.join(AQUI, "..", "vocab.json"), encoding="utf-8")))

# ---------------------------------------------------------------- fatos
# Cada item: (lista de perguntas, resposta)
FATOS = [
    # ---------- História do Brasil
    (["Quem descobriu o Brasil?", "Quem chegou ao Brasil em 1500?"],
     "Pedro Álvares Cabral chegou ao Brasil em 1500."),
    (["Em que ano o Brasil foi descoberto?", "Quando os portugueses chegaram ao Brasil?"],
     "Os portugueses chegaram ao Brasil em 1500."),
    (["Quando foi a independência do Brasil?", "Em que ano o Brasil ficou independente?"],
     "A independência do Brasil foi em 7 de setembro de 1822."),
    (["Quem proclamou a independência do Brasil?"],
     "Dom Pedro I proclamou a independência do Brasil em 1822."),
    (["Quem foi Dom Pedro I?"],
     "Dom Pedro I foi o primeiro imperador do Brasil. Ele proclamou a independência em 1822."),
    (["Quem foi Dom Pedro II?"],
     "Dom Pedro II foi o segundo e último imperador do Brasil. Governou de 1840 a 1889."),
    (["Quando foi a abolição da escravidão no Brasil?", "Quando acabou a escravidão no Brasil?"],
     "A escravidão foi abolida no Brasil em 13 de maio de 1888, com a Lei Áurea."),
    (["O que foi a Lei Áurea?", "Quem assinou a Lei Áurea?"],
     "A Lei Áurea acabou com a escravidão no Brasil em 1888. Foi assinada pela Princesa Isabel."),
    (["Quando o Brasil virou república?", "Quando foi a Proclamação da República?"],
     "A República foi proclamada em 15 de novembro de 1889."),
    (["Quem proclamou a República no Brasil?"],
     "O marechal Deodoro da Fonseca proclamou a República em 1889."),
    (["Quem foi o primeiro presidente do Brasil?"],
     "O primeiro presidente do Brasil foi Deodoro da Fonseca."),
    (["Quem foi Tiradentes?"],
     "Tiradentes foi um líder da Inconfidência Mineira. Ele foi executado em 1792 e hoje é herói nacional."),
    (["O que foi a Inconfidência Mineira?"],
     "Foi um movimento em Minas Gerais, em 1789, contra o domínio de Portugal."),
    (["Quem foi Zumbi dos Palmares?"],
     "Zumbi foi o último líder do Quilombo dos Palmares e um símbolo da luta contra a escravidão."),
    (["Quem foi Getúlio Vargas?"],
     "Getúlio Vargas foi presidente do Brasil por muitos anos, a partir de 1930. Criou leis trabalhistas."),
    (["Quando Brasília foi inaugurada?", "Quem construiu Brasília?"],
     "Brasília foi inaugurada em 1960, no governo de Juscelino Kubitschek."),
    (["Qual foi a primeira capital do Brasil?"],
     "A primeira capital do Brasil foi Salvador."),
    (["Quando começou a ditadura militar no Brasil?"],
     "A ditadura militar no Brasil começou em 1964 e terminou em 1985."),
    # ---------- História mundial
    (["Quando começou a Primeira Guerra Mundial?"],
     "A Primeira Guerra Mundial começou em 1914 e terminou em 1918."),
    (["Quando começou a Segunda Guerra Mundial?"],
     "A Segunda Guerra Mundial começou em 1939 e terminou em 1945."),
    (["Quando terminou a Segunda Guerra Mundial?"],
     "A Segunda Guerra Mundial terminou em 1945."),
    (["Quem foi Napoleão?", "Quem foi Napoleão Bonaparte?"],
     "Napoleão Bonaparte foi um general e imperador da França no começo do século XIX."),
    (["O que foi a Revolução Francesa?", "Quando foi a Revolução Francesa?"],
     "A Revolução Francesa começou em 1789 e acabou com o poder absoluto dos reis na França."),
    (["Quem descobriu a América?", "Quem foi Cristóvão Colombo?"],
     "Cristóvão Colombo chegou à América em 1492."),
    (["Quem foi o primeiro homem a pisar na Lua?"],
     "Neil Armstrong foi o primeiro homem a pisar na Lua, em 1969."),
    (["Quando o homem chegou à Lua?"],
     "O homem chegou à Lua em 1969, com a missão Apollo 11."),
    (["Quem foi Júlio César?"],
     "Júlio César foi um general e político da Roma antiga."),
    (["O que foi o Império Romano?"],
     "Foi um grande império da Antiguidade, com centro na cidade de Roma."),
    (["Quem construiu as pirâmides?", "Onde ficam as pirâmides?"],
     "As pirâmides mais famosas ficam no Egito e foram construídas pelos antigos egípcios."),
    (["Quando caiu o Muro de Berlim?"],
     "O Muro de Berlim caiu em 1989."),
    (["Quem foi Martin Luther King?"],
     "Martin Luther King foi um líder americano que lutou pelos direitos civis dos negros."),
    (["Quem foi Nelson Mandela?"],
     "Nelson Mandela lutou contra o apartheid e foi presidente da África do Sul."),
    (["Quem foi Albert Einstein?"],
     "Albert Einstein foi um físico famoso pela teoria da relatividade."),
    (["Quem foi Isaac Newton?"],
     "Isaac Newton foi um cientista inglês que descreveu a lei da gravidade."),
    (["Quem inventou a lâmpada?"],
     "Thomas Edison ficou famoso por criar uma lâmpada elétrica prática."),
    (["Quem inventou o avião?", "Quem foi Santos Dumont?"],
     "Santos Dumont foi um brasileiro pioneiro da aviação. Ele voou com o 14-Bis em 1906."),
    (["Quem pintou a Mona Lisa?"],
     "A Mona Lisa foi pintada por Leonardo da Vinci."),
    # ---------- Livros e autores (nos dois sentidos)
    (["Quem escreveu Os Lusíadas?", "De quem é Os Lusíadas?", "Qual o autor de Os Lusíadas?"],
     "Os Lusíadas foi escrito por Luís de Camões."),
    (["Quem foi Camões?", "Quem foi Luís de Camões?"],
     "Luís de Camões foi um poeta português, autor de Os Lusíadas."),
    (["Quem escreveu Dom Casmurro?", "De quem é Dom Casmurro?", "Qual o autor de Dom Casmurro?"],
     "Dom Casmurro foi escrito por Machado de Assis."),
    (["Quem escreveu Memórias Póstumas de Brás Cubas?"],
     "Memórias Póstumas de Brás Cubas foi escrito por Machado de Assis."),
    (["Quem foi Machado de Assis?"],
     "Machado de Assis foi um escritor brasileiro, autor de Dom Casmurro e fundador da Academia Brasileira de Letras."),
    (["Quem escreveu O Guarani?", "Quem escreveu Iracema?"],
     "O Guarani e Iracema foram escritos por José de Alencar."),
    (["Quem foi José de Alencar?"],
     "José de Alencar foi um escritor brasileiro, autor de O Guarani e Iracema."),
    (["Quem escreveu Os Maias?", "Quem escreveu O Primo Basílio?"],
     "Os Maias e O Primo Basílio foram escritos por Eça de Queirós."),
    (["Quem foi Eça de Queirós?"],
     "Eça de Queirós foi um escritor português, autor de Os Maias."),
    (["Quem escreveu O Cortiço?"],
     "O Cortiço foi escrito por Aluísio Azevedo."),
    (["Quem escreveu Os Sertões?"],
     "Os Sertões foi escrito por Euclides da Cunha."),
    (["Quem escreveu Grande Sertão: Veredas?"],
     "Grande Sertão: Veredas foi escrito por Guimarães Rosa."),
    (["Quem escreveu Vidas Secas?"],
     "Vidas Secas foi escrito por Graciliano Ramos."),
    (["Quem escreveu O Sítio do Picapau Amarelo?", "Quem foi Monteiro Lobato?"],
     "Monteiro Lobato foi o autor do Sítio do Picapau Amarelo."),
    (["Quem escreveu Dom Quixote?"],
     "Dom Quixote foi escrito por Miguel de Cervantes."),
    (["Quem escreveu Romeu e Julieta?", "Quem foi Shakespeare?"],
     "Romeu e Julieta foi escrito por William Shakespeare, um dramaturgo inglês."),
    (["Quem escreveu O Pequeno Príncipe?"],
     "O Pequeno Príncipe foi escrito por Antoine de Saint-Exupéry."),
    # ---------- Geografia
    (["Qual a capital do Brasil?"], "A capital do Brasil é Brasília."),
    (["Qual a capital de Portugal?"], "A capital de Portugal é Lisboa."),
    (["Qual a capital da França?"], "A capital da França é Paris."),
    (["Qual a capital da Argentina?"], "A capital da Argentina é Buenos Aires."),
    (["Qual a capital dos Estados Unidos?"], "A capital dos Estados Unidos é Washington."),
    (["Qual a capital da Espanha?"], "A capital da Espanha é Madri."),
    (["Qual a capital da Itália?"], "A capital da Itália é Roma."),
    (["Qual a capital do Japão?"], "A capital do Japão é Tóquio."),
    (["Qual a capital da Inglaterra?"], "A capital da Inglaterra é Londres."),
    (["Qual a capital da Alemanha?"], "A capital da Alemanha é Berlim."),
    (["Qual a capital da China?"], "A capital da China é Pequim."),
    (["Qual a capital de São Paulo?"], "A capital do estado de São Paulo é a cidade de São Paulo."),
    (["Qual a capital da Bahia?"], "A capital da Bahia é Salvador."),
    (["Qual a capital de Minas Gerais?"], "A capital de Minas Gerais é Belo Horizonte."),
    (["Qual a capital do Rio Grande do Sul?"], "A capital do Rio Grande do Sul é Porto Alegre."),
    (["Qual a capital de Pernambuco?"], "A capital de Pernambuco é Recife."),
    (["Qual a capital do Ceará?"], "A capital do Ceará é Fortaleza."),
    (["Qual a capital do Amazonas?"], "A capital do Amazonas é Manaus."),
    (["Quantos estados tem o Brasil?"], "O Brasil tem 26 estados e o Distrito Federal."),
    (["Qual o maior país do mundo?"], "O maior país do mundo é a Rússia."),
    (["Qual o maior país da América do Sul?"], "O maior país da América do Sul é o Brasil."),
    (["Qual o maior rio do Brasil?", "Qual o maior rio do mundo?"],
     "O rio Amazonas é o maior rio do mundo em volume de água."),
    (["Qual o maior oceano?"], "O maior oceano é o Pacífico."),
    (["Qual a maior floresta do mundo?"], "A maior floresta tropical do mundo é a Amazônia."),
    (["Qual a montanha mais alta do mundo?"], "A montanha mais alta do mundo é o Everest."),
    (["Quantos continentes existem?"],
     "Existem 6 continentes: América, Europa, Ásia, África, Oceania e Antártida."),
    (["Que língua se fala no Brasil?"], "No Brasil se fala português."),
    # ---------- Ciência
    (["Quantos planetas tem o sistema solar?"], "O sistema solar tem 8 planetas."),
    (["Qual o maior planeta do sistema solar?"], "O maior planeta do sistema solar é Júpiter."),
    (["Qual o planeta mais perto do Sol?"], "O planeta mais perto do Sol é Mercúrio."),
    (["Em que planeta nós vivemos?"], "Nós vivemos no planeta Terra."),
    (["O que é o Sol?"], "O Sol é uma estrela. Ele dá luz e calor para a Terra."),
    (["O que é a Lua?"], "A Lua é o satélite natural da Terra."),
    (["Por que o céu é azul?"],
     "O céu é azul porque o ar espalha mais a luz azul do Sol do que as outras cores."),
    (["De que é feita a água?", "Qual a fórmula da água?"],
     "A água é feita de hidrogênio e oxigênio. Sua fórmula é H2O."),
    (["Em que temperatura a água ferve?"], "A água ferve a 100 graus Celsius, ao nível do mar."),
    (["Em que temperatura a água congela?"], "A água congela a 0 grau Celsius."),
    (["O que as plantas precisam para viver?"],
     "As plantas precisam de luz, água, ar e nutrientes do solo."),
    (["O que é fotossíntese?"],
     "Fotossíntese é o processo em que as plantas usam a luz do Sol para fazer seu alimento."),
    (["Que gás nós respiramos?"], "Nós respiramos oxigênio."),
    (["Quantos ossos tem o corpo humano?"], "O corpo humano adulto tem 206 ossos."),
    (["Qual o maior órgão do corpo humano?"], "O maior órgão do corpo humano é a pele."),
    (["O que o coração faz?"], "O coração bombeia o sangue para todo o corpo."),
    (["Qual o maior animal do mundo?"], "O maior animal do mundo é a baleia-azul."),
    (["Qual o animal mais rápido?"], "O animal terrestre mais rápido é o guepardo."),
    (["A baleia é um peixe?"], "Não. A baleia é um mamífero."),
    (["O morcego é uma ave?"], "Não. O morcego é um mamífero que voa."),
    # ---------- Conhecimentos gerais
    (["Quantos dias tem um ano?"], "Um ano tem 365 dias, e 366 nos anos bissextos."),
    (["Quantos meses tem um ano?"], "Um ano tem 12 meses."),
    (["Quantos dias tem uma semana?"], "Uma semana tem 7 dias."),
    (["Quantas horas tem um dia?"], "Um dia tem 24 horas."),
    (["Quantos minutos tem uma hora?"], "Uma hora tem 60 minutos."),
    (["Quantos segundos tem um minuto?"], "Um minuto tem 60 segundos."),
    (["Quais são as cores do arco-íris?"],
     "As cores do arco-íris são vermelho, laranja, amarelo, verde, azul, anil e violeta."),
    (["Quais são as cores da bandeira do Brasil?"],
     "A bandeira do Brasil tem verde, amarelo, azul e branco."),
    (["O que está escrito na bandeira do Brasil?"], "Na bandeira do Brasil está escrito Ordem e Progresso."),
    (["Quantas vezes o Brasil ganhou a Copa do Mundo?"], "O Brasil ganhou a Copa do Mundo 5 vezes."),
    (["Quem foi Pelé?"], "Pelé foi um jogador de futebol brasileiro, considerado um dos maiores da história."),
    (["Qual o esporte mais popular do Brasil?"], "O esporte mais popular do Brasil é o futebol."),
    (["Qual a moeda do Brasil?"], "A moeda do Brasil é o real."),
    (["Quantas letras tem o alfabeto?"], "O alfabeto da língua portuguesa tem 26 letras."),
    (["Quais são as vogais?"], "As vogais são a, e, i, o, u."),
    # ---------- Matemática (conceitos)
    (["O que é um número par?"], "Um número par pode ser dividido por 2 sem sobrar nada. Exemplos: 2, 4, 6."),
    (["O que é um número ímpar?"], "Um número ímpar não pode ser dividido por 2 sem sobrar resto. Exemplos: 1, 3, 5."),
    (["Quantos lados tem um triângulo?"], "Um triângulo tem 3 lados."),
    (["Quantos lados tem um quadrado?"], "Um quadrado tem 4 lados iguais."),
    (["Quantos lados tem um pentágono?"], "Um pentágono tem 5 lados."),
    (["Quantos lados tem um hexágono?"], "Um hexágono tem 6 lados."),
    (["Quanto é a metade de 10?"], "A metade de 10 é 5."),
    (["Quanto é a metade de 100?"], "A metade de 100 é 50."),
    (["Quanto é o dobro de 5?"], "O dobro de 5 é 10."),
    (["Quanto é uma dúzia?"], "Uma dúzia é 12."),
    (["Quantos centímetros tem um metro?"], "Um metro tem 100 centímetros."),
    (["Quantos gramas tem um quilo?"], "Um quilo tem 1000 gramas."),
    (["O que é o número pi?"], "Pi é aproximadamente 3,14. É a razão entre o perímetro e o diâmetro de um círculo."),
]

# ---------------------------------------------------------------- bate-papo casual
CASUAL = [
    (["e ai blz", "eai beleza", "e aí, beleza?", "blz?", "suave?"], "Beleza! E com você, tudo certo?"),
    (["td bem?", "tudo bem?", "tudo bom?", "como vc ta?", "como voce esta?"], "Tudo ótimo! E você?"),
    (["to bem", "tô bem", "bem tbm", "de boa"], "Que bom! Sobre o que quer conversar?"),
    (["o que voce faz?", "oq vc faz", "o que vc sabe fazer?"],
     "Eu converso e respondo perguntas sobre história, matemática e conhecimentos gerais."),
    (["quem é vc?", "quem e voce", "qm é vc"], "Eu sou o Mini LLM, uma IA pequena criada do zero."),
    (["vc é inteligente?", "voce e inteligente"], "Eu sou uma IA pequena. Sei algumas coisas, mas posso errar."),
    (["obrigado", "obg", "vlw", "valeu"], "De nada! Se quiser, pode perguntar mais."),
    (["tchau", "flw", "falou", "até mais"], "Tchau! Foi bom conversar com você."),
    (["kkkk", "kkkkk", "haha"], "Que bom que gostou!"),
    (["me ajuda", "preciso de ajuda"], "Claro! Me diz o que você precisa."),
    (["me conta uma curiosidade", "fala uma curiosidade"],
     "Sabia que o coração bombeia o sangue para todo o corpo o dia inteiro, sem parar?"),
]

# ---------------------------------------------------------------- matemática
NUM = {"+": ["mais", "+"], "-": ["menos", "-"], "x": ["vezes", "x", "*"]}


def contas():
    itens = []
    for a in range(0, 21):
        for b in range(0, 21):
            itens.append(("+", a, b, a + b))
    for a in range(0, 21):
        for b in range(0, a + 1):
            itens.append(("-", a, b, a - b))
    for a in range(1, 11):
        for b in range(1, 11):
            itens.append(("x", a, b, a * b))
    return itens


def pergunta_conta(op, a, b):
    s = random.choice(NUM[op])
    modelo = random.choice([
        "Quanto é {a} {s} {b}?", "quanto é {a} {s} {b}", "quanto e {a} {s} {b}", "{a} {s} {b}",
        "{a}{s}{b}", "quanto da {a} {s} {b}", "qnt é {a} {s} {b}?", "Me diz quanto é {a} {s} {b}",
    ])
    if modelo == "{a}{s}{b}" and s.isalpha():
        modelo = "{a} {s} {b}"
    return modelo.format(a=a, s=s, b=b)


def resposta_conta(op, a, b, r):
    simb = {"+": "+", "-": "-", "x": "x"}[op]
    return f"{a} {simb} {b} = {r}."


# ---------------------------------------------------------------- escrita casual
def sem_acento(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")


GIRIAS = [(" você", " vc"), ("Você", "vc"), (" por que", " pq"), ("Por que", "pq"), (" que ", " q "),
          ("tudo", "td"), (" também", " tbm"), (" quanto", " qnt")]


def casual(q):
    r = random.random()
    if r < 0.35:
        return q
    s = q
    if random.random() < 0.7:
        s = s.lower()
    if random.random() < 0.6:
        s = sem_acento(s)
    if random.random() < 0.6:
        s = s.rstrip("?!.")
    if random.random() < 0.4:
        for a, b in GIRIAS:
            s = s.replace(a, b)
    return s


def limpo(s):
    return all(c in VOCAB for c in s)


def turno(q, a):
    return f"Usuário: {q}\nIA: {a}\n"


# ---------------------------------------------------------------- montagem
blocos = []
pares = []
for qs, a in FATOS + CASUAL:
    for q in qs:
        pares.append((q, a))

# 1) cada pergunta, muitas vezes, com variações casuais
for _ in range(45):
    for q, a in pares:
        blocos.append(turno(casual(q), a) + "\n")

# 2) contas
for _ in range(14):
    for op, a, b, r in contas():
        blocos.append(turno(casual(pergunta_conta(op, a, b)), resposta_conta(op, a, b, r)) + "\n")

# 3) conversas com 2 a 4 turnos misturando tudo
todas_contas = contas()
for _ in range(12000):
    t = []
    if random.random() < 0.5:
        q, a = random.choice(CASUAL[:2])
        t.append(turno(casual(random.choice(q)), a))
    for _ in range(random.randint(1, 3)):
        if random.random() < 0.3:
            op, x, y, r = random.choice(todas_contas)
            t.append(turno(casual(pergunta_conta(op, x, y)), resposta_conta(op, x, y, r)))
        else:
            qs, a = random.choice(FATOS)
            t.append(turno(casual(random.choice(qs)), a))
    blocos.append("".join(t) + "\n")

# 4) parte do chat2 para não esquecer
antigos = open(os.path.join(AQUI, "chat2.txt"), encoding="utf-8").read().split("\n\n")
antigos = [b.strip("\n") + "\n\n" for b in antigos if b.strip()]
random.shuffle(antigos)
blocos += antigos[:15000]

blocos = [b for b in blocos if limpo(b)]
random.shuffle(blocos)
saida = os.path.join(AQUI, "chat3.txt")
open(saida, "w", encoding="utf-8").write("".join(blocos))
print(f"{len(blocos)} blocos, {sum(map(len, blocos)) / 1e6:.1f} M caracteres -> {saida}")
