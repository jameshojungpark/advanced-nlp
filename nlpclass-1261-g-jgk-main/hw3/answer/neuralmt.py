import os
import re
import sys
import glob
import math
import optparse
from tqdm import tqdm

import spacy

import torch
from torch import nn
from torchtext.vocab import build_vocab_from_iterator
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader


class hp:
    pad_idx = 0
    sos_idx = 1
    eos_idx = 2
    unk_idx = 3
    lex_min_freq = 1

    # architecture
    hidden_dim = 256
    embed_dim = 256
    n_layers = 2
    dropout = 0.2
    batch_size = 32
    num_epochs = 10
    lexicon_cap = 25000

    # training
    max_lr = 1e-4
    cycle_length = 3000

    # generation
    max_len = 50

    # decoding (defaults of the command line options added in __main__)
    beam_size = 10      # beam width, 1 = greedy search
    len_alpha = 1.5     # hypotheses are ranked by log p(y|x) / len(y)**len_alpha
    max_len_a = 1.5     # output length limit = max_len_a * len(source) + max_len_b
    max_len_b = 10      # (len(source) counts <sos> and <eos>)

    # system
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---YOUR ASSIGNMENT---
# -- Step 1: Baseline ---
# The attention module is completely broken now. Fix it using the definition
# given in the HW description.
class AttentionModule(nn.Module):
    def __init__(self, attention_dim):
        """
        You shouldn't deleted/change any of the following defs, they are
        essential for successfully loading the saved model.
        """
        super(AttentionModule, self).__init__()
        self.W_enc = nn.Linear(attention_dim, attention_dim, bias=False)
        self.W_dec = nn.Linear(attention_dim, attention_dim, bias=False)
        self.V_att = nn.Linear(attention_dim, 1, bias=False)
        return

    def calcAlpha(self, decoder_hidden, encoder_out):
        """
        param encoder_out: (seq, batch, dim), the encoder states h^enc_i
        param decoder_hidden: (1, batch, dim), the top layer decoder state h^dec
        returns alpha: (batch, seq, 1), a distribution over the source positions
        """
        # score_i = W_enc(h^enc_i) + W_dec(h^dec); h^dec is broadcast over i
        score = self.W_enc(encoder_out) + self.W_dec(decoder_hidden)  # (seq, batch, dim)
        # alpha = softmax(V_att tanh(score)), normalised over the source positions
        energy = self.V_att(torch.tanh(score))                       # (seq, batch, 1)
        alpha = torch.nn.functional.softmax(energy.permute(1, 0, 2), dim=1)
        return alpha                                                  # (batch, seq, 1)

    def forward(self, decoder_hidden, encoder_out):
        """
        encoder_out: (seq, batch, dim),
        decoder_hidden: (1, batch, dim)
        returns the context vector (1, batch, dim) and alpha (1, batch, seq)
        """
        alpha = self.calcAlpha(decoder_hidden, encoder_out)           # (batch, seq, 1)
        # c = sum_i alpha_i * h^enc_i, as (batch, 1, seq) @ (batch, seq, dim)
        context = torch.bmm(alpha.permute(0, 2, 1),
                            encoder_out.permute(1, 0, 2))             # (batch, 1, dim)
        return context.permute(1, 0, 2), alpha.permute(2, 0, 1)


# -- Step 2: Improvements ---
# Implement UNK replacement, BeamSearch, translation termination criteria here,
# you can change 'greedyDecoder' and 'translate'.
def greedyDecoder(decoder, encoder_out, encoder_hidden, maxLen):
    seq1_len, batch_size, _ = encoder_out.size()
    target_vocab_size = decoder.target_vocab_size

    outputs = torch.autograd.Variable(
        encoder_out.data.new(maxLen, batch_size, target_vocab_size))
    alphas = torch.zeros(maxLen, batch_size, seq1_len)
    # take what we need from encoder
    decoder_hidden = encoder_hidden[-decoder.n_layers:]
    # start token (ugly hack)
    output = torch.autograd.Variable(
        outputs.data.new(1, batch_size).fill_(hp.sos_idx).long())
    for t in range(maxLen):
        output, decoder_hidden, alpha = decoder(
            output, encoder_out, decoder_hidden)
        outputs[t] = output
        alphas[t] = alpha.data
        output = torch.autograd.Variable(output.data.max(dim=2)[1])
        if int(output.data) == hp.eos_idx:
            break
    return outputs, alphas.permute(1, 2, 0)


@torch.no_grad()
def beamSearch(models, source, beam_size=hp.beam_size, max_len=hp.max_len,
               len_alpha=hp.len_alpha):
    """
    Beam search for one source sentence. With several models it decodes with
    their ensemble: at every step the models' next word probabilities are
    averaged (each model keeps its own decoder state).

    param models: list of Seq2Seq models sharing the same vocabularies
    param source: (src_len, 1) tensor of source word indices
    param beam_size: number of live hypotheses kept at every step
    param max_len: maximum number of words to generate
    param len_alpha: finished hypotheses are compared by
        log p(y|x) / len(y)**len_alpha, so long translations are not unfairly
        penalised for having more (negative) log probabilities to add up
    returns (words, attention): the target word indices of the best
        translation (without <sos>/<eos>) and its (len(words), src_len)
        attention weights
    """
    src_len, device = source.size(0), source.device
    encoder_outs, hiddens = [], []
    for model in models:
        encoder_out, encoder_hidden = model.encoder(source)
        encoder_outs.append(encoder_out)                          # (src_len, 1, dim)
        hiddens.append(encoder_hidden[-model.decoder.n_layers:])  # (n_layers, 1, dim)

    # the live hypotheses, k of them, all starting with <sos>
    words = torch.full((1, 1), hp.sos_idx, dtype=torch.long, device=device)  # (k, t+1)
    scores = torch.zeros(1, device=device)                    # (k,) total log prob
    attention = torch.zeros(1, 0, src_len, device=device)     # (k, t, src_len)
    finished = []   # (normalised score, words, attention) of hypotheses with <eos>

    for t in range(max_len):
        k = words.size(0)
        prev = words[:, -1].unsqueeze(0)                      # (1, k)
        log_probs, alphas = [], []
        for i, model in enumerate(models):
            output, hiddens[i], alpha = model.decoder(
                prev, encoder_outs[i].repeat(1, k, 1), hiddens[i])
            log_probs.append(torch.log_softmax(output[0], dim=-1))  # (k, vocab)
            alphas.append(alpha[0])                                  # (k, src_len)
        # ensemble: average the models' probabilities (computed in log space)
        log_prob = (torch.logsumexp(torch.stack(log_probs), dim=0)
                    - math.log(len(models)))
        alpha = torch.stack(alphas).mean(dim=0)

        log_prob[:, hp.pad_idx] = -float('inf')     # never a valid output
        log_prob[:, hp.sos_idx] = -float('inf')
        if t == 0:
            log_prob[:, hp.eos_idx] = -float('inf')  # no empty translations

        # extend every hypothesis by every word and take the 2k best: enough
        # to still have k live hypotheses if some of them end with <eos>
        vocab_size = log_prob.size(1)
        candidates = (scores.unsqueeze(1) + log_prob).view(-1)
        top_scores, top_ids = candidates.topk(min(2 * beam_size, candidates.numel()))
        top_hyps = torch.div(top_ids, vocab_size, rounding_mode='floor').tolist()
        top_words = (top_ids % vocab_size).tolist()

        keep = []
        for score, hyp, word in zip(top_scores.tolist(), top_hyps, top_words):
            if word == hp.eos_idx:
                # a complete translation; its length (t + 1) counts <eos>
                finished.append((score / (t + 1) ** len_alpha,
                                 words[hyp, 1:].tolist(), attention[hyp]))
            else:
                keep.append((score, hyp, word))
            if len(keep) == beam_size:
                break

        # termination criterion: stop once beam_size translations are complete
        if len(finished) >= beam_size or not keep:
            break

        index = torch.tensor([hyp for _, hyp, _ in keep], device=device)
        new_words = torch.tensor([[word] for _, _, word in keep], device=device)
        words = torch.cat([words[index], new_words], dim=1)
        scores = torch.tensor([score for score, _, _ in keep], device=device)
        attention = torch.cat([attention[index], alpha[index].unsqueeze(1)], dim=1)
        hiddens = [hidden[:, index] for hidden in hiddens]
    else:
        # length limit reached: the live hypotheses count as complete too
        for i in range(words.size(0)):
            finished.append((scores[i].item() / max_len ** len_alpha,
                             words[i, 1:].tolist(), attention[i]))

    if not finished:   # cannot happen with a vocabulary, but never return nothing
        finished.append((0.0, words[0, 1:].tolist(), attention[0]))
    _, best_words, best_attention = max(finished, key=lambda h: h[0])
    return best_words, best_attention


def replaceUnk(words, attention, src_words):
    """
    Unknown word replacement (Luong et al., 2015): every <unk> in the output
    is replaced by the source word that received the most attention when the
    <unk> was generated. Rare words are mostly names, numbers and technical
    terms that are often written the same way in German and English, and a
    copied word can never score worse than <unk>, which matches nothing.

    param words: the output words
    param attention: (len(words), len(src_words)) attention weights
    param src_words: the source words, including <sos> and <eos>
    """
    if attention.size(0) != len(words) or attention.size(1) != len(src_words):
        return words
    replaced = []
    for t, word in enumerate(words):
        if word == '<unk>':
            if len(src_words) <= 2:
                continue                       # empty source: drop the <unk>
            weights = attention[t].clone()
            weights[0] = weights[-1] = -1.0    # never copy <sos> or <eos>
            word = src_words[int(weights.argmax())]
        replaced.append(word)
    return replaced


def fixTokenisation(words):
    """
    The target side of the training data was re-tokenised by spaCy, which
    splits the contractions 'm and 've into ' m and ' ve, while the reference
    translations keep them as single tokens ("i 'm", "we 've"). BLEU is
    computed on whitespace tokens, so join them back together.
    """
    fixed = []
    for word in words:
        if len(fixed) > 1 and fixed[-1] == "'" and word in ("m", "ve"):
            fixed[-1] = "'" + word
        else:
            fixed.append(word)
    return fixed


def loadEnsemble(main_file, spec, main_model):
    """
    Loads the extra models used for ensemble decoding (the -e option):
    'auto' takes every other seq2seq_E*.pt file in the directory of the main
    model, 'none' disables ensembling, anything else is a comma separated list
    of model files. Models with a different vocabulary are skipped.
    """
    if spec.lower() == 'none':
        return []
    if spec.lower() == 'auto':
        folder = os.path.dirname(main_file) or '.'
        files = sorted(glob.glob(os.path.join(folder, 'seq2seq_E*.pt')))
    else:
        files = [f for f in spec.split(',') if f]
    extra = []
    for file in files:
        if os.path.realpath(file) == os.path.realpath(main_file):
            continue
        model = Seq2Seq(build=False)
        model.load(file)
        if (model.params['srcLex'].get_itos() != main_model.params['srcLex'].get_itos() or
                model.params['tgtLex'].get_itos() != main_model.params['tgtLex'].get_itos()):
            print("skipping {}: different vocabulary".format(file), file=sys.stderr)
            continue
        model.to(hp.device)
        model.eval()
        extra.append(model)
    return extra


def translate(model, input_dl, models=None, beam_size=hp.beam_size,
              len_alpha=hp.len_alpha, unk_replace=True):
    """
    Translates every sentence of input_dl (batch size 1, in order) with beam
    search, then replaces <unk> words and fixes the tokenisation.

    param models: the models to ensemble, defaults to [model]
    """
    models = models or [model]
    itos = model.params['tgtLex'].get_itos()
    # input_dl wraps the list of tokenised source sentences; UNK replacement
    # needs the actual source words, which the index tensors no longer contain
    sources = getattr(input_dl, 'dataset', None)
    results = []
    for i, batch in tqdm(enumerate(input_dl), total=len(input_dl)):
        f, e = batch
        max_len = int(hp.max_len_a * f.size(0) + hp.max_len_b)
        output, attention = beamSearch(models, f, beam_size, max_len, len_alpha)
        words = [itos[w] for w in output]
        if unk_replace and sources is not None:
            src_words = ['<sos>'] + list(sources[i][0]) + ['<eos>']
            words = replaceUnk(words, attention, src_words)
        results.append(" ".join(fixTokenisation(words)))
    return results


# ---Model Definition etc.---
# DO NOT MODIFY ANYTHING BELOW HERE


class Encoder(nn.Module):
    """
    Encoder class
    """
    def __init__(self, source_vocab_size, embed_dim, hidden_dim,
                 n_layers, dropout):
        super(Encoder, self).__init__()
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(source_vocab_size, embed_dim,
                                  padding_idx=hp.pad_idx)
        self.rnn = nn.GRU(embed_dim,
                          hidden_dim,
                          n_layers,
                          dropout=dropout,
                          bidirectional=True)

    def forward(self, source, hidden=None):
        """
        param source: batched input indices
        param hidden: initial hidden value of self.rnn
        output (encoder_out, encoder_hidden):
            encoder_hidden: the encoder RNN states of length len(source)
            encoder_out: the final encoder states, both direction summed up
                together h^{forward} + h^{backward}
        """
        embedded = self.embed(source)  # (batch_size, seq_len, embed_dim)
        # get encoded states (encoder_hidden)
        encoder_out, encoder_hidden = self.rnn(embedded, hidden)

        # sum bidirectional outputs
        encoder_final = (encoder_out[:, :, :self.hidden_dim] +  # forward
                         encoder_out[:, :, self.hidden_dim:])   # backward

        # encoder_final:  (seq_len, batch_size, hidden_dim)
        # encoder_hidden: (n_layers * num_directions, batch_size, hidden_dim)
        return encoder_final, encoder_hidden


class Decoder(nn.Module):
    def __init__(self, target_vocab_size,
                 embed_dim, hidden_dim,
                 n_layers,
                 dropout):
        super(Decoder, self).__init__()
        self.target_vocab_size = target_vocab_size
        self.n_layers = n_layers
        self.embed = nn.Embedding(target_vocab_size,
                                  embed_dim,
                                  padding_idx=hp.pad_idx)
        self.attention = AttentionModule(hidden_dim)

        self.rnn = nn.GRU(embed_dim + hidden_dim,
                          hidden_dim,
                          n_layers,
                          dropout=dropout)

        self.out = nn.Linear(hidden_dim * 2, target_vocab_size)

    def forward(self, output, encoder_out, decoder_hidden):
        """
        decodes one output frame
        """
        embedded = self.embed(output)  # (1, batch, embed_dim)
        context, alpha = self.attention(decoder_hidden[-1:], encoder_out)
        # 1, 1, 50 (seq, batch, hidden_dim)
        rnn_output, decoder_hidden =\
            self.rnn(torch.cat([embedded, context], dim=2), decoder_hidden)
        output = self.out(torch.cat([rnn_output, context], 2))
        return output, decoder_hidden, alpha


class Seq2Seq(nn.Module):
    def __init__(self, srcLex=None, tgtLex=None, build=True):
        super(Seq2Seq, self).__init__()
        # If we are loading the model, we don't build it here
        if build is True:
            self.params = {
                'srcLex': srcLex,
                'tgtLex': tgtLex,
                'srcLexSize': len(srcLex.vocab),
                'tgtLexSize': len(tgtLex.vocab),
                'embed_dim': hp.embed_dim,
                'hidden_dim': hp.hidden_dim,
                'n_layers': hp.n_layers,
                'dropout': hp.dropout,
                'maxLen': hp.max_len,
            }
            self.build()

    def build(self):
        # self.params are loaded, start building the model accordingly
        self.encoder = Encoder(
            source_vocab_size=self.params['srcLexSize'],
            embed_dim=self.params['embed_dim'],
            hidden_dim=self.params['hidden_dim'],
            n_layers=self.params['n_layers'],
            dropout=self.params['dropout'])
        self.decoder = Decoder(
            target_vocab_size=self.params['tgtLexSize'],
            embed_dim=self.params['embed_dim'],
            hidden_dim=self.params['hidden_dim'],
            n_layers=self.params['n_layers'],
            dropout=self.params['dropout'])
        self.maxLen = self.params['maxLen']

    def forward(self, source, maxLen=None):
        """
        This method implements greedy decoding
        param source: batched input indices
        param maxLen: maximum length of generated output
        """
        if maxLen is None:
            maxLen = self.maxLen
        encoder_out, encoder_hidden = self.encoder(source)

        return greedyDecoder(self.decoder, encoder_out, encoder_hidden,
                             maxLen)

    def tgt2txt(self, tgt):
        return " ".join([self.params['tgtLex'].get_itos()[int(i)] for i in tgt])

    def save(self, file):
        torch.save((self.params, self.state_dict()), file)

    def load(self, file):
        self.params, state_dict = torch.load(file, map_location='cpu')
        self.build()
        self.load_state_dict(state_dict)

# Load Tokeniser
token_en = spacy.load("en_core_web_sm") # Load the English model to tokenize English text
token_de = spacy.load("de_core_news_sm") # Load the German model to tokenize German text


def tokenise_en(text):
    """
    Tokenize an English text and return a list of tokens
    """
    return [token.text for token in token_en.tokenizer(text)]


def tokenise_de(text):
    """
    Tokenize a German text and return a list of tokens
    """
    return [token.text for token in token_de.tokenizer(text)]


def nl_load(inFile, linesToLoad=sys.maxsize, tokeniser=None):
    if tokeniser is not None:
        return [tokeniser(e.lower().strip()) for e in open(inFile, 'r')][:linesToLoad]
    else:
        return [e.lower().strip().split() for e in open(inFile, 'r')][:linesToLoad]


class Dataset(torch.utils.data.Dataset):
    def __init__(self, src="../data/train.tok.de", tgt="../data/train.tok.en",
                 srcLex=None, tgtLex=None, linesToLoad=sys.maxsize) -> None:
        self.source = nl_load(src, linesToLoad, tokeniser=tokenise_de)
        self.target = nl_load(tgt, linesToLoad, tokeniser=tokenise_en)
        self.srcLex = srcLex
        self.tgtLex = tgtLex
        return

    def __getitem__(self, idx) -> torch.Tensor:
        # load one sample by index, e.g like this:
        source_sample = self.source[idx]
        target_sample = self.target[idx]
        return source_sample, target_sample

    def __len__(self):
        return len(self.source)

    def build_vocab(self):
        """
        Construct vocabulary for both src and tgt using loaded data, returns said
        lex
        """
        def get_tokens(data_iter, place):
            for de, en in data_iter:
                if place == 0:
                    yield de
                else:
                    yield en
    
        self.srcLex = build_vocab_from_iterator(
            get_tokens(self, 0),
            min_freq = hp.lex_min_freq,
            specials = ['<pad>', '<sos>', '<eos>', '<unk>'],
            special_first=True
        )
        self.srcLex.set_default_index(self.srcLex['<unk>'])
        
        self.tgtLex = build_vocab_from_iterator(
            get_tokens(self, 1),
            min_freq = hp.lex_min_freq,
            specials = ['<pad>', '<sos>', '<eos>', '<unk>'],
            special_first=True
        )
        self.tgtLex.set_default_index(self.tgtLex['<unk>'])
        assert self.srcLex['<pad>'] == self.tgtLex['<pad>'] == hp.pad_idx
        assert self.srcLex['<sos>'] == self.srcLex['<sos>'] == hp.sos_idx
        assert self.srcLex['<eos>'] == self.srcLex['<eos>'] == hp.eos_idx
        assert self.srcLex['<unk>'] == self.srcLex['<unk>'] == hp.unk_idx
        return self.srcLex, self.tgtLex


def collate_batch(batch, srcLex, tgtLex):
    source, target = [], []
    for f, e in batch:
        source.append(torch.tensor([srcLex[f_tok] for f_tok in ['<sos>'] + f + ['<eos>']]))
        target.append(torch.tensor([tgtLex[e_tok] for e_tok in ['<sos>'] + e + ['<eos>']]))

    source = pad_sequence(source, padding_value=hp.pad_idx)
    target = pad_sequence(target, padding_value=hp.pad_idx)
    return source.to(hp.device), target.to(hp.device)


def loadTestData(srcFile, srcLex, device=0, linesToLoad=sys.maxsize):
    test_iter = Dataset(srcFile, srcFile, srcLex, srcLex, linesToLoad=linesToLoad)
    test_dl = DataLoader(list(test_iter), batch_size=1, shuffle=False, 
                         collate_fn=lambda batch:collate_batch(batch, srcLex, srcLex))
    return test_dl

if __name__ == '__main__':
    optparser = optparse.OptionParser()
    optparser.add_option(
        "-m", "--model", dest="model", default=os.path.join('data', 'seq2seq_E049.pt'), 
        help="model file")
    optparser.add_option(
        "-i", "--input", dest="input", default=os.path.join('data', 'input', 'dev.txt'),
        help="input file")
    optparser.add_option(
        "-n", "--num", dest="num", default=sys.maxsize, type='int',
        help="num of lines to load")
    # options added for the extensions (zipout.py only passes -i, so the
    # defaults are the settings used for the submitted output)
    optparser.add_option(
        "-k", "--beam", dest="beam", default=hp.beam_size, type='int',
        help="beam size, 1 = greedy decoding [default: %default]")
    optparser.add_option(
        "-a", "--alpha", dest="alpha", default=hp.len_alpha, type='float',
        help="length normalisation exponent, 0 = none [default: %default]")
    optparser.add_option(
        "-e", "--ensemble", dest="ensemble", default='auto',
        help="extra model files to ensemble with -m (comma separated); "
             "'auto' uses every other seq2seq_E*.pt next to the -m file, "
             "'none' disables ensembling [default: %default]")
    optparser.add_option(
        "-u", "--no-unk-replace", dest="unk_replace", default=True,
        action="store_false", help="leave <unk> in the output")
    (opts, _) = optparser.parse_args()

    model = Seq2Seq(build=False)
    model.load(opts.model)
    model.to(hp.device)
    model.eval()
    models = [model] + loadEnsemble(opts.model, opts.ensemble, model)
    print("decoding with {} model(s), beam size {}, alpha {}, unk replacement {}"
          .format(len(models), opts.beam, opts.alpha, opts.unk_replace),
          file=sys.stderr)
    # loading test dataset

    test_dl = loadTestData(opts.input, model.params['srcLex'],
                           device=hp.device, linesToLoad=opts.num)
    results = translate(model, test_dl, models=models, beam_size=opts.beam,
                        len_alpha=opts.alpha, unk_replace=opts.unk_replace)
    print("\n".join(results))
