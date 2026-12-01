import argparse, gzip, json, logging, math, os, re, sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def make_cache(layers):
    try:
        from transformers import DynamicCache
    except ImportError:
        return tuple((k, v) for k, v in layers)
    cache = DynamicCache()
    for i, (k, v) in enumerate(layers):
        cache.update(k, v, i)
    return cache


def cache_layers(cache):
    if isinstance(cache, (tuple, list)):
        return [(k, v) for k, v in cache]
    if hasattr(cache, 'layers'):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def reorder_cache(cache, rows):
    return make_cache([(k.index_select(0, rows), v.index_select(0, rows)) for k, v in cache_layers(cache)])


class PrefixTuningLM(nn.Module):

    CONFIG_NAME = 'prefix_config.json'
    WEIGHTS_NAME = 'prefix.pt'

    def __init__(self, basemodel, num_virtual_tokens=5, prefix_projection=False, prefix_hidden=512):
        super().__init__()
        self.basemodel = basemodel
        self.lm = AutoModelForCausalLM.from_pretrained(basemodel).float()
        self.lm.requires_grad_(False)
        self.lm.eval()
        config = self.lm.config
        self.n_layer = config.num_hidden_layers
        self.n_head = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_virtual_tokens = num_virtual_tokens
        self.prefix_projection = prefix_projection
        self.prefix_hidden = prefix_hidden
        kv_size = self.n_layer * 2 * config.hidden_size
        self.prefix = nn.Parameter(torch.zeros(num_virtual_tokens, kv_size))
        if prefix_projection:
            self.prefix_embedding = nn.Parameter(torch.randn(num_virtual_tokens, config.hidden_size))
            self.prefix_mlp = nn.Sequential(
                nn.Linear(config.hidden_size, prefix_hidden),
                nn.Tanh(),
                nn.Linear(prefix_hidden, kv_size),
            )
            nn.init.zeros_(self.prefix_mlp[-1].weight)
            nn.init.zeros_(self.prefix_mlp[-1].bias)
        self.metadata = {}

    def train(self, mode=True):
        super().train(mode)
        self.lm.eval()
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def init_prefix_from_text(self, tokenizer, text):
        ids = tokenizer(text)['input_ids']
        ids = (ids * math.ceil(self.num_virtual_tokens / len(ids)))[:self.num_virtual_tokens]
        ids = torch.tensor([ids], device=self.prefix.device)
        out = self.lm.base_model(input_ids=ids, use_cache=True)
        kv = torch.stack([torch.stack(layer) for layer in cache_layers(out.past_key_values)])
        kv = kv.squeeze(2).permute(3, 0, 1, 2, 4).reshape(self.num_virtual_tokens, -1)
        self.prefix.copy_(kv)

    @torch.no_grad()
    def init_prefix_randomly(self):
        if self.prefix_projection:
            self.prefix.zero_()
            self.prefix_mlp[-1].reset_parameters()
        else:
            self.prefix.normal_()

    def prefix_activations(self):
        if self.prefix_projection:
            return self.prefix + self.prefix_mlp(self.prefix_embedding)
        return self.prefix

    def prefix_cache(self, batch_size):
        kv = self.prefix_activations().view(self.num_virtual_tokens, self.n_layer, 2, self.n_head, self.head_dim)
        kv = kv.permute(1, 2, 3, 0, 4)
        return make_cache([
            (kv[i, 0].expand(batch_size, -1, -1, -1), kv[i, 1].expand(batch_size, -1, -1, -1))
            for i in range(self.n_layer)
        ])

    def position_ids(self, attention_mask):
        return (attention_mask.long().cumsum(-1) - 1).clamp(min=0) + self.num_virtual_tokens

    def with_prefix(self, attention_mask):
        ones = attention_mask.new_ones(attention_mask.size(0), self.num_virtual_tokens)
        return torch.cat([ones, attention_mask], dim=1)

    def run_lm(self, input_ids, attention_mask, position_ids, past_key_values):
        out = self.lm.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return out.last_hidden_state, out.past_key_values

    def forward(self, input_ids, attention_mask, labels):
        hidden, _ = self.run_lm(
            input_ids,
            self.with_prefix(attention_mask),
            self.position_ids(attention_mask),
            self.prefix_cache(input_ids.size(0)),
        )
        targets = labels[:, 1:]
        keep = targets != -100
        logits = self.lm.get_output_embeddings()(hidden[:, :-1][keep])
        return F.cross_entropy(logits.float(), targets[keep])

    @torch.no_grad()
    def beam_search(self, input_ids, attention_mask, eos_token_id, num_beams=5, max_new_tokens=80, length_penalty=1.0):
        B, K = input_ids.size(0), num_beams
        dev = input_ids.device
        input_ids = input_ids.repeat_interleave(K, dim=0)
        attention_mask = attention_mask.repeat_interleave(K, dim=0)
        position_ids = self.position_ids(attention_mask)
        full_mask = self.with_prefix(attention_mask)
        hidden, cache = self.run_lm(input_ids, full_mask, position_ids, self.prefix_cache(B * K))
        next_position = position_ids[:, -1:] + 1
        lm_head = self.lm.get_output_embeddings()

        scores = torch.full((B, K), float('-inf'), device=dev)
        scores[:, 0] = 0.0
        scores = scores.view(-1)
        generated = input_ids.new_empty(B * K, 0)
        hypotheses = [[] for _ in range(B)]
        done = [False] * B

        for step in range(max_new_tokens):
            logprobs = F.log_softmax(lm_head(hidden[:, -1]).float(), dim=-1)
            if step == 0:
                logprobs[:, eos_token_id] = float('-inf')
            vocab = logprobs.size(-1)
            top_scores, top_ids = (scores.unsqueeze(1) + logprobs).view(B, K * vocab).topk(2 * K, dim=1)
            top_scores, top_ids = top_scores.tolist(), top_ids.tolist()

            new_scores, new_tokens, source_rows = [], [], []
            for b in range(B):
                beams = []
                if not done[b]:
                    for rank, (score, idx) in enumerate(zip(top_scores[b], top_ids[b])):
                        beam, token = divmod(idx, vocab)
                        row = b * K + beam
                        if token == eos_token_id:
                            if rank < K:
                                hyp = generated[row].tolist()
                                hypotheses[b].append((score / (len(hyp) + 1) ** length_penalty, hyp, True))
                        else:
                            beams.append((score, token, row))
                            if len(beams) == K:
                                break
                    done[b] = self._beam_done(hypotheses[b], beams[0][0] / (step + 1) ** length_penalty, K)
                if done[b]:
                    beams = [(float('-inf'), eos_token_id, b * K)] * K
                for score, token, row in beams:
                    new_scores.append(score)
                    new_tokens.append(token)
                    source_rows.append(row)
            if all(done):
                break

            source_rows = torch.tensor(source_rows, device=dev)
            scores = torch.tensor(new_scores, device=dev)
            new_tokens = torch.tensor(new_tokens, device=dev).unsqueeze(1)
            generated = torch.cat([generated[source_rows], new_tokens], dim=1)
            if step + 1 == max_new_tokens:
                break
            cache = reorder_cache(cache, source_rows)
            full_mask = torch.cat([full_mask[source_rows], full_mask.new_ones(B * K, 1)], dim=1)
            hidden, cache = self.run_lm(new_tokens, full_mask, next_position, cache)
            next_position = next_position + 1

        for b in range(B):
            if not done[b]:
                for row in range(b * K, (b + 1) * K):
                    if scores[row] > float('-inf'):
                        hyp = generated[row].tolist()
                        hypotheses[b].append((scores[row].item() / len(hyp) ** length_penalty, hyp, False))
        return [sorted(h, key=lambda x: (x[2], x[0]), reverse=True) for h in hypotheses]

    @staticmethod
    def _beam_done(hypotheses, best_running_score, num_beams):
        if len(hypotheses) < num_beams:
            return False
        worst_kept = sorted((h[0] for h in hypotheses), reverse=True)[num_beams - 1]
        return worst_kept >= best_running_score

    def save_pretrained(self, path, **extra_config):
        os.makedirs(path, exist_ok=True)
        with torch.no_grad():
            torch.save(self.prefix_activations().detach().cpu(), os.path.join(path, self.WEIGHTS_NAME))
        config = {
            'basemodel': self.basemodel,
            'num_virtual_tokens': self.num_virtual_tokens,
            'trained_with_prefix_projection': self.prefix_projection,
            'prefix_hidden': self.prefix_hidden,
            **extra_config,
        }
        with open(os.path.join(path, self.CONFIG_NAME), 'w') as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, path):
        with open(os.path.join(path, cls.CONFIG_NAME)) as f:
            config = json.load(f)
        model = cls(config['basemodel'], config['num_virtual_tokens'], prefix_projection=False)
        prefix = torch.load(os.path.join(path, cls.WEIGHTS_NAME), map_location='cpu')
        with torch.no_grad():
            model.prefix.copy_(prefix)
        model.metadata = config
        return model


FIELD_STOPWORDS = {'the', 'less', 'more', 'than', 'out', 'of', '£', '-'}


def table_fields(table):
    fields = [field.partition(' : ') for field in table.split('|')]
    return [(key.strip(), value.strip()) for key, _, value in fields if value.strip()]


def missing_fields(table, text):
    text = text.lower().replace('center', 'centre')
    missing = 0
    for key, value in table_fields(table):
        if key == 'family friendly':
            patterns = [r'\b(famil|kid|child|adult)']
        else:
            words = [w for w in value.lower().split() if w not in FIELD_STOPWORDS]
            patterns = [r'\b' + re.escape(w) + (r'\b' if w.isdigit() else '') for w in words]
        if not all(re.search(pattern, text) for pattern in patterns):
            missing += 1
    return missing


def describe_table(table):
    f = dict(table_fields(table))
    text = f"{f.get('name', 'This place')} is a {f.get('Type', 'place')}"
    if 'food' in f:
        text += f" serving {f['food']} food"
    if 'area' in f:
        text += f" in the {f['area']}"
    if 'near' in f:
        text += f" near {f['near']}"
    text += ' .'
    if 'price' in f:
        text += f" Its price range is {f['price']} ."
    if 'customer rating' in f:
        text += f" It has a {f['customer rating']} customer rating ."
    if 'family friendly' in f:
        text += ' It is family - friendly .' if f['family friendly'] == 'yes' else ' It is not family - friendly .'
    return text


HF_FIELD_NAMES = {'eatType': 'Type', 'priceRange': 'price', 'customerRating': 'customer rating',
                  'familyFriendly': 'family friendly'}


def e2e_tokenize(text):
    text = re.sub(r'([£,!?;:()"-])', r' \1 ', text)
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', ' . ', text)
    text = re.sub(r"'s\b", " 's", text)
    return ' '.join(text.split())


def hf_table_to_pipes(meaning_representation):
    fields = re.findall(r'\s*([^,\[]+)\[([^\]]*)\]', meaning_representation)
    return ' | '.join(f'{HF_FIELD_NAMES.get(k.strip(), k.strip())} : {e2e_tokenize(v)}' for k, v in fields)


class TableToText:

    INIT_TEXT = 'Table to text:\n'

    def __init__(
            self,
            modelfile,
            modelsuffix='.pt',
            basemodel='distilgpt2',
            traindata=os.path.join('data', 'train.txt.gz'),
            epochs=5,
            batchsize=4,
            lr=5e-5,
            virtualtokens=5,
            prefixprojection=False,
            prefixhidden=512,
            randominit=False,
            beamsize=5,
            rerank=True
        ):
        # the input sentences will be handled using this object, you do not need to manually encode input sentence words
        self.tokenizer = AutoTokenizer.from_pretrained(basemodel)
        self.tokenizer_pad_token_id = self.tokenizer.eos_token_id \
            if self.tokenizer.pad_token_id is None else self.tokenizer.pad_token_id
        self.traindata = traindata
        self.modelfile = modelfile
        self.modelsuffix = modelsuffix
        self.basemodel = basemodel
        self.epochs = epochs
        self.batchsize = batchsize
        self.lr = lr
        self.virtualtokens = virtualtokens
        self.prefixprojection = prefixprojection
        self.prefixhidden = prefixhidden
        self.randominit = randominit
        self.beamsize = beamsize
        self.rerank = rerank
        self.prompt = "Convert the following table into English text: "
        self.separator = "\nEnglish text:"
        self.max_length = 256
        self.max_new_tokens = 80
        self.decode_batchsize = 16

    def format_source(self, table):
        return f"{self.prompt}{' '.join(table.split())}{self.separator}"

    def read_pairs(self):
        if os.path.isfile(self.traindata):
            opener = gzip.open if self.traindata.endswith('.gz') else open
            with opener(self.traindata, 'rt', encoding='utf-8') as f:
                for line in f:
                    if '||' in line:
                        table, text = line.split('||', 1)
                        yield table, text
        elif self.traindata.endswith(('.gz', '.txt')):
            raise FileNotFoundError(f"training data {self.traindata} not found (run from the prefixtune directory?)")
        else:
            from datasets import load_dataset
            for example in load_dataset(self.traindata, split='train'):
                yield hf_table_to_pipes(example['meaning_representation']), e2e_tokenize(example['human_reference'])

    def preprocess_function(self, pairs):
        tables, texts = zip(*pairs)
        source_ids = self.tokenizer([self.format_source(t) for t in tables])['input_ids']
        target_ids = self.tokenizer([' ' + ' '.join(t.split()) for t in texts])['input_ids']
        examples = []
        for source, target in zip(source_ids, target_ids):
            target = target + [self.tokenizer.eos_token_id]
            examples.append({
                'input_ids': (source + target)[:self.max_length],
                'labels': ([-100] * len(source) + target)[:self.max_length],
            })
        return examples

    def collate(self, batch):
        length = max(len(example['input_ids']) for example in batch)
        input_ids = torch.full((len(batch), length), self.tokenizer_pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
        labels = torch.full((len(batch), length), -100, dtype=torch.long)
        for i, example in enumerate(batch):
            n = len(example['input_ids'])
            input_ids[i, :n] = torch.tensor(example['input_ids'])
            attention_mask[i, :n] = 1
            labels[i, :n] = torch.tensor(example['labels'])
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}

    def get_data(self):
        pairs = list(self.read_pairs())
        print(f"Loaded {len(pairs)} training pairs from {self.traindata}", file=sys.stderr)
        return DataLoader(
            self.preprocess_function(pairs),
            batch_size=self.batchsize,
            shuffle=True,
            collate_fn=self.collate,
            pin_memory=(device.type == 'cuda'),
        )

    def train(self):
        torch.manual_seed(0)
        train_loader = self.get_data()
        model = PrefixTuningLM(self.basemodel, self.virtualtokens, self.prefixprojection, self.prefixhidden)
        if self.randominit:
            model.init_prefix_randomly()
        else:
            model.init_prefix_from_text(self.tokenizer, self.INIT_TEXT)
        model = model.to(device)
        trainable = sum(p.numel() for p in model.trainable_parameters())
        frozen = sum(p.numel() for p in model.lm.parameters())
        print(f"trainable params: {trainable:,} || frozen LM params: {frozen:,} || "
              f"trainable%: {100 * trainable / frozen:.3f}", file=sys.stderr)

        optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=self.lr)
        lr_scheduler = get_linear_schedule_with_warmup(
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=(len(train_loader) * self.epochs),
        )

        for epoch in range(self.epochs):
            model.train()
            total_loss, steps = 0.0, 0
            progress = tqdm(train_loader, desc=f"epoch {epoch}", file=sys.stderr)
            for batch in progress:
                batch = {k: v.to(device) for k, v in batch.items()}
                loss = model(**batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                total_loss += loss.item()
                steps += 1
                if steps % 50 == 0:
                    progress.set_postfix(loss=f"{total_loss / steps:.3f}")
            print(f"epoch {epoch}: mean training loss {total_loss / steps:.4f}", file=sys.stderr)
            logging.info(f"epoch {epoch}: mean training loss {total_loss / steps:.4f}")

            if epoch == self.epochs - 1:
                epoch_str = '' # last epoch so do not use epoch number in model filename
            else:
                epoch_str = str(epoch)
            savefile = self.modelfile + epoch_str + self.modelsuffix
            model.save_pretrained(savefile, input_format={'prompt': self.prompt, 'separator': self.separator})

    def load_model(self, path):
        model = PrefixTuningLM.from_pretrained(path)
        input_format = model.metadata.get('input_format', {})
        self.prompt = input_format.get('prompt', self.prompt)
        self.separator = input_format.get('separator', self.separator)
        if model.basemodel != self.basemodel:
            print(f"{path} was trained on {model.basemodel}; using it instead of {self.basemodel}", file=sys.stderr)
            self.tokenizer = AutoTokenizer.from_pretrained(model.basemodel)
        return model.to(device).eval()

    def decode(self, model, inputfile):
        inputpath = Path(inputfile)
        assert inputpath.exists()
        with inputpath.open() as f:
            lines = [line for line in f.read().splitlines() if len(line) > 0 and not line.isspace()]
        decoder_output = []
        for start in tqdm(range(0, len(lines), self.decode_batchsize), desc="decoding", file=sys.stderr):
            outputs = self.predict_batch(model, lines[start:start + self.decode_batchsize])
            for i, predicted_line in enumerate(outputs, start):
                decoder_output.append(f"{i}||{predicted_line}")
        return decoder_output

    def predict(self, model, src):
        return self.predict_batch(model, [src])[0]

    def predict_batch(self, model, tables):
        encoded = [self.tokenizer(self.format_source(table))['input_ids'] for table in tables]
        length = max(len(ids) for ids in encoded)
        input_ids = torch.full((len(encoded), length), self.tokenizer_pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(encoded):
            input_ids[i, length - len(ids):] = torch.tensor(ids)
            attention_mask[i, length - len(ids):] = 1
        all_hypotheses = model.beam_search(
            input_ids.to(device), attention_mask.to(device), self.tokenizer.eos_token_id,
            num_beams=self.beamsize, max_new_tokens=self.max_new_tokens,
        )
        return [self.choose(table, hypotheses[:self.beamsize]) for table, hypotheses in zip(tables, all_hypotheses)]

    def choose(self, table, hypotheses):
        candidates = []
        for score, ids, finished in hypotheses:
            text = self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            text = ' '.join(text.replace('||', ' ').split())
            if text:
                coverage = -missing_fields(table, text) if self.rerank else 0
                candidates.append(((finished, coverage, score), text))
        if not candidates:
            return describe_table(table)
        return max(candidates, key=lambda candidate: candidate[0])[1]


if __name__ == '__main__':
    argparser = argparse.ArgumentParser()
    argparser.add_argument("-i", "--inputfile", dest="inputfile",
                            default=os.path.join('data', 'input', 'dev.txt'),
                             help="produce table to text output for these input tables")
    argparser.add_argument("-t", "--traindata", dest="traindata",
                            default=os.path.join('data', 'train.txt.gz'),
                            help="training data: a local 'table||text' file in the dev/test input format "
                                 "[default: data/train.txt.gz] or the name of a hugging face E2E dataset "
                                 "such as e2e_nlg_cleaned (converted to the dev/test format)")
    argparser.add_argument("-v", "--virtualtokens", dest="virtualtokens",
                            type=int, default=5,
                            help="number of virtual prompt tokens for prefix tuning")
    argparser.add_argument("-p", "--prefixprojection", dest="prefixprojection",
                            action="store_true", default=False,
                            help="whether to project the prefix embeddings")
    argparser.add_argument("--prefixhidden", dest="prefixhidden", type=int, default=512,
                            help="hidden size of the prefix projection MLP [default: 512]")
    argparser.add_argument("--randominit", dest="randominit", action="store_true", default=False,
                            help="initialise the prefix randomly (as peft does) instead of from real words")
    argparser.add_argument("-k", "--beamsize", dest="beamsize", type=int, default=5,
                            help="beam size for decoding [default: 5]")
    argparser.add_argument("--norerank", dest="rerank", action="store_false", default=True,
                            help="do not rerank the final beams by how many table values they mention")
    argparser.add_argument("-m", "--modelfile", dest="modelfile",
                            default=os.path.join('data', 'peft'),
                            help="filename without suffix for model files")
    argparser.add_argument("-s", "--modelsuffix", dest="modelsuffix", default='.pt',
                            help="filename suffix for model files")
    argparser.add_argument("-M", "--basemodel", dest="basemodel",
                            default='distilgpt2',
                            help="The base huggingface pretrained model to be used as the encoder.")
    argparser.add_argument("-e", "--epochs", dest="epochs", type=int, default=1,
                            help="number of epochs [default: 1]")
    argparser.add_argument("-b", "--batchsize", dest="batchsize", type=int, default=16,
                            help="batch size [default: 16]")
    argparser.add_argument("-r", "--lr", dest="lr", type=float, default=5e-5,
                            help="the learning rate used to finetune the BERT-like encoder module.")
    argparser.add_argument("-f", "--force", dest="force", action="store_true", default=False,
                            help="force training phase (warning: can be slow)")
    argparser.add_argument("-l", "--logfile", dest="logfile", default=None,
                            help="log file for debugging")
    opts = argparser.parse_args()
    if opts.logfile is not None:
        logging.basicConfig(filename=opts.logfile, filemode='w', level=logging.DEBUG)
    modelfile = opts.modelfile
    if modelfile.endswith('.pt'):
        modelfile = modelfile.removesuffix('.pt')
    table_to_text = TableToText(
                        modelfile,
                        modelsuffix=opts.modelsuffix,
                        basemodel=opts.basemodel,
                        traindata=opts.traindata,
                        epochs=opts.epochs,
                        batchsize=opts.batchsize,
                        lr=opts.lr,
                        virtualtokens=opts.virtualtokens,
                        prefixprojection=opts.prefixprojection,
                        prefixhidden=opts.prefixhidden,
                        randominit=opts.randominit,
                        beamsize=opts.beamsize,
                        rerank=opts.rerank
                    )
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    modelpath = modelfile + opts.modelsuffix
    if not os.path.isdir(modelpath) or opts.force:
        print(f"Could not find modelfile {modelpath} or -f used. Starting training.", file=sys.stderr)
        table_to_text.train()
        print("Training done.", file=sys.stderr)
    # use the model file if available and opts.force is False
    assert(os.path.isdir(modelpath))
    print(f"Found modelfile {modelpath}. Starting decoding.", file=sys.stderr)
    model = table_to_text.load_model(modelpath)
    decoder_output = table_to_text.decode(model, opts.inputfile)
    print("\n".join(decoder_output))