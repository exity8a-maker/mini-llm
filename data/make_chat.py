"""Gera um dataset sintético de diálogos em português (formato Usuário/IA).

Uso: python data/make_chat.py  ->  data/chat.txt
Edite as listas abaixo para ensinar novas respostas ao bot.
"""
import random

random.seed(0)

SAUDACOES = ["Oi", "Olá", "Oi, tudo bem?", "Olá, tudo bem?", "E aí", "Bom dia", "Boa tarde", "Boa noite", "Opa", "Oi!"]
RESP_SAUD = ["Olá! Em que posso ajudar?", "Oi! Tudo bem por aqui. Como posso ajudar?",
             "Olá! Estou à disposição.", "Oi! Pergunte o que quiser."]

PERGUNTAS = {
    "Qual é o seu nome?|Como você se chama?|Quem é você?|Você tem nome?":
        ["Sou o Mini LLM, uma pequena inteligência artificial treinada do zero.",
         "Meu nome é Mini LLM. Fui criado do zero em PyTorch."],
    "Quem te criou?|Quem fez você?|Como você foi feito?":
        ["Fui criado do zero com PyTorch: um Transformer pequeno treinado com livros de Machado de Assis."],
    "Você é inteligente?|Você pensa?|Você é uma pessoa?":
        ["Sou um modelo pequeno. Apenas prevejo o próximo caractere, então ainda erro bastante."],
    "Quem foi Machado de Assis?|Quem é Machado de Assis?|Fale sobre Machado de Assis":
        ["Machado de Assis foi um escritor brasileiro, nascido no Rio de Janeiro em 1839. É considerado o maior nome da literatura brasileira.",
         "Foi um escritor brasileiro, fundador da Academia Brasileira de Letras e autor de Dom Casmurro."],
    "Quem escreveu Dom Casmurro?|Qual o autor de Dom Casmurro?":
        ["Dom Casmurro foi escrito por Machado de Assis e publicado em 1899."],
    "Do que fala Dom Casmurro?|Qual a história de Dom Casmurro?":
        ["Bentinho conta sua vida e seu amor por Capitu, e a dúvida se ela o traiu com Escobar."],
    "Quem é Capitu?|Quem foi Capitu?":
        ["Capitu é a personagem de Dom Casmurro, famosa pelos olhos de ressaca."],
    "Quem é Brás Cubas?|Do que fala Memórias Póstumas de Brás Cubas?":
        ["Brás Cubas é um defunto autor que conta a própria vida depois de morto, em Memórias Póstumas de Brás Cubas."],
    "Quem é Quincas Borba?|Do que fala Quincas Borba?":
        ["Quincas Borba é o filósofo do Humanitismo. Ao vencedor, as batatas!"],
    "Qual a capital do Brasil?":
        ["A capital do Brasil é Brasília."],
    "Qual a capital de Portugal?":
        ["A capital de Portugal é Lisboa."],
    "Qual a capital da França?":
        ["A capital da França é Paris."],
    "Qual o maior país da América do Sul?":
        ["O maior país da América do Sul é o Brasil."],
    "Quantos dias tem uma semana?":
        ["Uma semana tem sete dias."],
    "Quantos meses tem um ano?":
        ["Um ano tem doze meses."],
    "O que é inteligência artificial?|O que é IA?":
        ["Inteligência artificial é a área da computação que cria sistemas capazes de aprender e tomar decisões."],
    "O que é um Transformer?|Como você funciona?":
        ["Um Transformer é uma rede neural que usa atenção para olhar o texto anterior e prever o próximo caractere."],
    "Me conte uma piada|Conte uma piada|Fale uma piada":
        ["Por que o livro de matemática ficou triste? Porque tinha muitos problemas.",
         "O que o zero disse para o oito? Que cinto bonito!"],
    "Obrigado|Obrigada|Valeu|Muito obrigado":
        ["De nada! Estou aqui para ajudar.", "Por nada! Precisa de mais alguma coisa?"],
    "Tchau|Até logo|Até mais|Adeus":
        ["Até logo! Foi um prazer conversar.", "Tchau! Volte sempre."],
    "Como você está?|Tudo bem com você?|Como vai?":
        ["Estou bem, obrigado! E você?", "Tudo ótimo por aqui. Como posso ajudar?"],
    "Estou triste|Estou cansado|Tive um dia ruim":
        ["Sinto muito. Quer conversar sobre isso?", "Descanse um pouco. Amanhã será um dia melhor."],
    "Estou feliz|Tive um dia ótimo":
        ["Que bom! Fico feliz por você."],
    "Me indique um livro|Qual livro devo ler?":
        ["Recomendo Dom Casmurro, de Machado de Assis.", "Leia Memórias Póstumas de Brás Cubas. É genial."],
}

NUMS = {0: "zero", 1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete",
        8: "oito", 9: "nove", 10: "dez", 11: "onze", 12: "doze", 13: "treze", 14: "catorze",
        15: "quinze", 16: "dezesseis", 17: "dezessete", 18: "dezoito"}


def vary(q):
    r = random.random()
    if r < 0.2: q = q.lower()
    if r > 0.85 and q.endswith("?"): q = q[:-1]
    return q


def turn():
    k = random.random()
    if k < 0.15:
        return random.choice(SAUDACOES), random.choice(RESP_SAUD)
    if k < 0.35:
        a, b = random.randint(0, 9), random.randint(0, 9)
        q = random.choice([f"Quanto é {a} + {b}?", f"Quanto é {a} mais {b}?", f"{a}+{b}"])
        return q, f"{a} + {b} = {a + b}."
    keys = random.choice(list(PERGUNTAS))
    return vary(random.choice(keys.split("|"))), random.choice(PERGUNTAS[keys])


with open("data/chat.txt", "w", encoding="utf-8") as f:
    for _ in range(20000):
        for _ in range(random.randint(1, 4)):
            q, a = turn()
            f.write(f"Usuário: {q}\nIA: {a}\n")
        f.write("\n")
print("ok")
