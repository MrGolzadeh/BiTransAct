import csv
import numpy as np
import torch

def get_embedding(rna):
    '''prepared for the embedding'''
    c = {'A':0,'C':1,'G':2,'U':3,'X':4}
    map = []
    for i in range(len(rna)):
        tmp = c[rna[i]]
        map.append(tmp)
    return map




def Smith_Waterman(seq1 ,seq2):
    '''perform sequence alignment using Smith-waterman algorithm'''
    gap = -1
    wc4 = ['AU', 'UA', 'GC', 'CG']
    w2 = ['GU', 'UG']

    match_score = {'AU': 1, 'UA': 1, 'CG': 1, 'GC': 1,
                   'GU': 0, 'UG': 0, 'AC': -1, 'CA': -1,
                   'AG': -1, 'UC': -1, 'GA': -1, 'AA': -1,
                   'CC': -1, 'GG': -1, 'UU': -1, 'CU': -1,
                   'XX':-1,'AX':-1,'XA':-1,'XC':-1,'CX':-1,
                   'GX':-1,'XG':-1,'UX':-1,'XU':-1}

    position = {'stop': 0, 'left': 1, 'up': 2, 'left_up': 3}

    m = len(seq1)
    n = len(seq2)
    score_matrix = np.zeros(( m +1, n+ 1))
    tracing_matrix = np.zeros((m + 1, n + 1))


    for i in range(m + 1):
        score_matrix[i][0] = i * gap
    for j in range(n + 1):
        score_matrix[0][j] = j * gap


    max_score = -1
    max_index = (-1, -1)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            # print(i,j)
            match_value = match_score[seq1[i - 1] + seq2[j - 1]]
            left_up = score_matrix[i - 1, j - 1] + match_value
            up = score_matrix[i - 1, j] + gap
            left = score_matrix[i, j - 1] + gap
            score_matrix[i, j] = max(left_up, left, up, 0)

            if score_matrix[i, j] == 0:
                tracing_matrix[i, j] = position['stop']
            elif score_matrix[i, j] == left:
                tracing_matrix[i, j] = position['left']
            elif score_matrix[i, j] == up:
                tracing_matrix[i, j] = position['up']
            elif score_matrix[i, j] == left_up:
                tracing_matrix[i, j] = position['left_up']
            if score_matrix[i, j] > max_score:
                max_index = (i, j)
                max_score = score_matrix[i, j]


    align_seq1 = ''
    align_seq2 = ''
    (max_i, max_j) = max_index

    while tracing_matrix[max_i, max_j] != position['stop']:
        if tracing_matrix[max_i, max_j] == position['up']:
            align_seq1 = seq1[max_i - 1] + align_seq1
            align_seq2 = '-' + align_seq2
            max_i = max_i - 1

        elif tracing_matrix[max_i, max_j] == position['left']:
            align_seq1 = '-' + align_seq1
            align_seq2 = seq2[max_j - 1] + align_seq2
            max_j = max_j - 1

        elif tracing_matrix[max_i, max_j] == position['left_up']:
            align_seq1 = seq1[max_i - 1] + align_seq1
            align_seq2 = seq2[max_j - 1] + align_seq2
            max_i = max_i - 1
            max_j = max_j - 1

    start_index = (max_i, max_j)

    # produce pattern
    pattern = ''
    for s1, s2 in zip(align_seq1, align_seq2):
        if s1 != '-':
            if s2 != '-':
                pair = s1 + s2
                if pair in wc4:
                    pattern += '|'
                elif pair in w2:
                    pattern += ':'
                else:
                    pattern += '-'
            else:
                pattern += '-'

        else:
            if s2 != '-':
                pattern += '-'
            else:
                pattern += '-'

    # generate the pair vector of mRNA(seq2)
    pair_vector_m = [0 for p in range(len(seq2))]
    _, start_j = start_index
    gap_m = align_seq2.count('-')
    gap_count_m = 0
    for i in range(len(seq2)):
        if i < start_j:
            pair_vector_m[i] = 0
        elif (i - start_j + gap_m) < len(align_seq2):
            align_p = i - start_j
            if align_seq2[align_p] == '-':
                gap_count_m += 1
            # print(align_p+gap_count_m,align_p+gap_count_m)
            if align_seq1[align_p + gap_count_m] + align_seq2[align_p + gap_count_m] in wc4:
                pair_vector_m[i] = 1
            elif align_seq1[align_p + gap_count_m] + align_seq2[align_p + gap_count_m] in w2:
                pair_vector_m[i] = 2

    pair_vector_mi = [0 for p in range(len(seq1))]
    start_i, _ = start_index
    gap_count_mi = 0
    gap_mi = align_seq1.count('-')

    for i in range(len(seq1)):
        if i < start_i:
            pair_vector_mi[i] = 0
        elif (i - start_i + gap_mi) < len(align_seq1):
            align_p = i - start_i
            if align_seq1[align_p] == '-':
                gap_count_mi += 1
            if align_seq1[align_p + gap_count_mi] + align_seq2[align_p + gap_count_mi] in wc4:
                pair_vector_mi[i] = 1
            elif align_seq1[align_p + gap_count_mi] + align_seq2[align_p + gap_count_mi] in w2:
                pair_vector_mi[i] = 2


    return max_score, pair_vector_m, pair_vector_mi




def get_interaction_map(mirna,mrna):
    '''for training: get the pairing vector and prepare it for the embedding'''
    seed = mirna[:10]
    seed_score, seed_pair_m, seed_pair_mi = Smith_Waterman(seed,mrna[5:35])
    fseed_pair_mi = seed_pair_mi + [0] * (len(mirna) - 10)
    fseed_pair_m = [0] * 5 + seed_pair_m + [0] * 5

    return fseed_pair_m, fseed_pair_mi




def get_interaction_map_for_test(mirna,mrna):
    '''for testing samples larger than 40nt'''
    len_m = len(mrna)
    len_mi = len(mirna)

    score, m_pair, mi_pair = Smith_Waterman(mirna[:10], mrna[5:35])
    map_m = [0] * 5 + m_pair + [0] * 5
    map_mi = mi_pair + (len_mi - 10) * [0]
    return map_m, map_mi


def get_interaction_map_for_test_short(mirna,mrna):
    '''for testing samples larger than 10nt but less than 40nt'''
    len_m = len(mrna)
    len_mi = len(mirna)

    score, m_pair, mi_pair = Smith_Waterman(mirna[:10], mrna[:])
    map_m = m_pair
    map_mi = mi_pair + (len_mi - 10) * [0]
    return map_m, map_mi








def records(path, training=False):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"mirna_id","mrna_id","mirna_seq","mrna_seq","label"}
        if training:
            required.add("split")
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Unexpected header: {path}")
        for index, row in enumerate(reader):
            if row["label"] not in ("0","1") or (training and row["split"] not in ("train","val")):
                raise ValueError(f"Invalid label/split: {path}, line {index+2}")
            row["label"] = int(row["label"])
            for key in ("mirna_seq","mrna_seq"):
                seq = row[key].strip().upper().replace("T","U")
                if not seq or set(seq)-set("ACGUXN"):
                    raise ValueError(f"Unexpected sequence: {path}, line {index+2}")
                row[key] = seq.replace("N","X")
            if len(row["mirna_seq"]) > 30 or (training and len(row["mrna_seq"]) != 40):
                raise ValueError(f"Unexpected site/miRNA length: {path}, line {index+2}")
            row["row_id"] = index
            yield row


def windows(sequence):
    reverse = sequence[::-1]
    if len(reverse) < 40:
        yield reverse.ljust(40,"X"), True
    else:
        for start in range(0,len(reverse)-39,5):
            yield reverse[start:start+40], False


def features(mirna, window, short=False):
    mirna = mirna.ljust(30,"X")
    pairing = (get_interaction_map_for_test_short if short else get_interaction_map)(mirna,window)
    return tuple(torch.tensor(v,dtype=torch.long) for v in
                 (get_embedding(window),get_embedding(mirna),*pairing))


def site_dataset(rows):
    from torch.utils.data import TensorDataset
    items = [features(row["mirna_seq"],row["mrna_seq"][::-1]) for row in rows]
    return TensorDataset(*(torch.stack(col) for col in zip(*items)),
                         torch.tensor([row["label"] for row in rows],dtype=torch.long))
