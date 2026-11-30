#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace std;

namespace Barenn {

// Cada imagem tem 64 atributos e pertence a uma das dez classes.
constexpr int entradas = 64;
constexpr int classes = 10;
constexpr int oculta1 = 32;
constexpr int oculta2 = 16;
constexpr int epocas = 51;
constexpr float taxa = 0.02f;
using Escores = array<float, classes>;

class DenseLayer {
    int in_features;
    int out_features;
    bool final;
    // Cada linha contígua liga todas as entradas a um neurônio de saída.
    vector<float> weights;
    vector<float> bias;
    vector<float> last_z;
    vector<float> output;
    vector<float> delta;
    vector<float> grad_in;

public:
    DenseLayer(int input_size, int output_size, bool is_final = false)
        : in_features(input_size), out_features(output_size), final(is_final),
          weights(input_size * output_size), bias(output_size),
          last_z(output_size), output(output_size), delta(output_size),
          grad_in(input_size) {
        mt19937 gen(1337);
        uniform_real_distribution<float> distribution(-0.05f, 0.05f);
        for (float& weight : weights) {
            weight = distribution(gen);
        }
    }

#ifdef BARENN_CUDA
    const vector<float>& Weights() const { return weights; }
    const vector<float>& Bias() const { return bias; }
#endif

    void Predict(const float* input, float* result, float* pre_activation = nullptr) const {
        for (int i = 0; i < out_features; ++i) {
            const float* row = weights.data() + i * in_features;
            float sum = bias[i];
            for (int j = 0; j < in_features; ++j) {
                sum += input[j] * row[j];
            }
            if (pre_activation) {
                pre_activation[i] = sum;
            }
            result[i] = final ? sum : max(0.0f, sum);
        }
    }

    const vector<float>& Forward(const vector<float>& input) {
        Predict(input.data(), output.data(), last_z.data());
        return output;
    }

    const vector<float>& Backward(const vector<float>& input,
                                  const vector<float>& grad_out,
                                  float learning_rate) {
        fill(grad_in.begin(), grad_in.end(), 0.0f);
        for (int i = 0; i < out_features; ++i) {
            delta[i] = final ? grad_out[i]
                             : grad_out[i] * (last_z[i] > 0.0f ? 1.0f : 0.0f);
        }

        for (int i = 0; i < out_features; ++i) {
            float* row = weights.data() + i * in_features;
            const float d = delta[i];
            // Cada gradiente ainda soma os termos na ordem dos neurônios.
            // Propaga o valor antigo antes de atualizar o peso da amostra.
            for (int j = 0; j < in_features; ++j) {
                grad_in[j] += d * row[j];
                row[j] -= learning_rate * (d * input[j]);
            }
            bias[i] -= learning_rate * d;
        }
        return grad_in;
    }
};

struct Amostra {
    vector<float> imagem;
    int rotulo;
};

vector<Amostra> ler_dados(const string& caminho) {
    ifstream arquivo(caminho);
    if (!arquivo) {
        throw runtime_error("Não foi possível abrir " + caminho);
    }

    vector<Amostra> dados;
    string linha;
    size_t numero_linha = 0;
    while (getline(arquivo, linha)) {
        ++numero_linha;
        istringstream campos(linha);
        Amostra amostra{};
        // Cada atributo deve ser seguido por vírgula, inclusive o último.
        for (int i = 0; i < entradas; ++i) {
            float valor;
            char separador;
            if (!(campos >> valor >> separador) || separador != ',' ||
                !isfinite(valor) || valor < 0 || valor > 16) {
                break;
            }
            // Converte os valores de [0, 16] para [0, 1].
            amostra.imagem.push_back(valor / 16.0f);
        }
        // Depois dos atributos, deve restar apenas o rótulo de 0 a 9.
        if (amostra.imagem.size() != entradas ||
            !(campos >> amostra.rotulo) ||
            amostra.rotulo < 0 || amostra.rotulo >= classes ||
            !(campos >> ws).eof()) {
            throw runtime_error(caminho + ":" + to_string(numero_linha) +
                " — esperados 64 atributos de 0 a 16 e um rótulo inteiro de 0 a 9");
        }
        dados.push_back(std::move(amostra));
    }
    if (arquivo.bad() || dados.empty()) {
        throw runtime_error("Falha de leitura ou arquivo vazio: " + caminho);
    }
    return dados;
}

// Calcula metade da soma dos erros quadráticos. O alvo vale 1 para a
// classe correta e 0 para as demais. O erro também é a derivada por escore.
float perda(const float* escores, int rotulo,
            vector<float>* gradiente = nullptr) {
    float total = 0;
    for (int i = 0; i < classes; ++i) {
        float erro = escores[i] - (i == rotulo ? 1.0f : 0.0f);
        total += 0.5f * erro * erro;
        if (gradiente) {
            (*gradiente)[i] = erro;
        }
    }
    return total;
}

size_t threads_avaliacao(size_t amostras) {
    const char* valor = getenv("BARENN_THREADS");
    if (!valor) {
        return min(amostras, size_t{4});
    }
    const string texto(valor);
    if (texto.empty() || texto.find_first_not_of("0123456789") != string::npos) {
        throw runtime_error("BARENN_THREADS deve ser um inteiro de 1 a 64.");
    }
    const auto n = stoul(texto);
    if (n < 1 || n > 64) {
        throw runtime_error("BARENN_THREADS deve ser um inteiro de 1 a 64.");
    }
    return min(amostras, static_cast<size_t>(n));
}

vector<Escores> prever_cpu(const DenseLayer& l1, const DenseLayer& l2,
                           const DenseLayer& l3, const vector<Amostra>& teste) {
    vector<Escores> escores(teste.size());
    const size_t threads = threads_avaliacao(teste.size());
    const auto executar = [&](size_t tarefa) {
        array<float, oculta1> saida1;
        array<float, oculta2> saida2;
        const size_t inicio = tarefa * teste.size() / threads;
        const size_t fim = (tarefa + 1) * teste.size() / threads;
        for (size_t i = inicio; i < fim; ++i) {
            l1.Predict(teste[i].imagem.data(), saida1.data());
            l2.Predict(saida1.data(), saida2.data());
            l3.Predict(saida2.data(), escores[i].data());
        }
    };

    const auto inicio = chrono::steady_clock::now();
    vector<thread> workers;
    workers.reserve(threads - 1);
    try {
        for (size_t i = 1; i < threads; ++i) {
            workers.emplace_back(executar, i);
        }
    } catch (...) {
        for (auto& worker : workers) {
            worker.join();
        }
        throw;
    }
    executar(0);
    for (auto& worker : workers) {
        worker.join();
    }

    if (getenv("BARENN_PROFILE")) {
        const chrono::duration<double> tempo = chrono::steady_clock::now() - inicio;
        cerr << "Inferencia CPU (s) " << tempo.count() << " | threads " << threads << '\n';
    }
    return escores;
}

void avaliar(const vector<Escores>& previsoes, const vector<Amostra>& teste) {
    struct Exemplo {
        size_t linha;
        int real;
        int previsto;
        int segundo;
        float maior_escore;
        float segundo_escore;
    };

    // Linhas representam a classe esperada e colunas, a classe prevista.
    array<array<size_t, classes>, classes> confusoes{};
    vector<Exemplo> exemplos;
    size_t acertos = 0;
    size_t exemplos_acerto = 0;
    size_t exemplos_erro = 0;
    double perda_total = 0;

    // Só fazemos forward aqui. Os pesos ficam fixos.
    for (size_t i = 0; i < teste.size(); ++i) {
        const auto& amostra = teste[i];
        const auto& escores = previsoes[i];
        // O índice do maior escore indica a classe prevista.
        int previsto = static_cast<int>(
            max_element(escores.begin(), escores.end()) - escores.begin());
        bool acertou = previsto == amostra.rotulo;
        acertos += acertou;
        ++confusoes[amostra.rotulo][previsto];
        perda_total += perda(escores.data(), amostra.rotulo);

        // Guarda até três acertos e três erros para ilustrar a saída.
        // A acurácia usa todas as imagens, inclusive as não exibidas.
        size_t& exemplos_tipo = acertou ? exemplos_acerto : exemplos_erro;
        if (exemplos_tipo < 3) {
            int segundo = previsto == 0 ? 1 : 0;
            for (int classe = 0; classe < classes; ++classe) {
                if (classe != previsto && escores[classe] > escores[segundo]) {
                    segundo = classe;
                }
            }
            exemplos.push_back({i + 1, amostra.rotulo, previsto, segundo,
                                escores[previsto], escores[segundo]});
            ++exemplos_tipo;
        }
    }

    cout << "\nAVALIACAO FINAL\n"
         << "Acuracia " << setprecision(1) << 100.0 * acertos / teste.size()
         << "% | " << acertos << " acertos em " << teste.size() << " imagens\n"
         << "Perda media " << setprecision(4) << perda_total / teste.size() << "\n";

    cout << "\nALGUMAS INFERENCIAS\n";
    cout << "Esperado  Previsto\n";

    for (const auto& exemplo : exemplos) {
        cout << right << setw(8) << exemplo.real
             << "  " << setw(8) << exemplo.previsto << '\n';
    }

    struct Confusao {
        int real;
        int previsto;
        size_t ocorrencias;
    };
    vector<Confusao> erros;
    for (int real = 0; real < classes; ++real) {
        for (int previsto = 0; previsto < classes; ++previsto) {
            if (real != previsto && confusoes[real][previsto] > 0) {
                erros.push_back({real, previsto, confusoes[real][previsto]});
            }
        }
    }
    // Ordena os pares incorretos do mais frequente para o menos frequente.
    stable_sort(erros.begin(), erros.end(), [](const auto& a, const auto& b) {
        return a.ocorrencias > b.ocorrencias;
    });
    cout << "\nCONFUSOES MAIS FREQUENTES\n";

    if (erros.empty()) {
        cout << "Nenhuma neste conjunto.\n";
    } else {
        cout << "Esperado  Previsto  Ocorrencias\n";

        for (size_t i = 0; i < min<size_t>(3, erros.size()); ++i) {
            const auto& erro = erros[i];
            cout << right << setw(8) << erro.real
                << "  " << setw(8) << erro.previsto
                << "  " << setw(11) << erro.ocorrencias << '\n';
        }
    }
}

void registrar_validacao(const array<double, epocas>& perdas,
                         const vector<Escores>& previsoes) {
    const char* caminho = getenv("BARENN_VALIDACAO");
    if (!caminho) {
        return;
    }

    ofstream arquivo(caminho);
    arquivo << scientific << setprecision(17);
    for (size_t i = 0; i < perdas.size(); ++i) {
        arquivo << "epoca," << i + 1 << ',' << perdas[i] << '\n';
    }
    for (size_t i = 0; i < previsoes.size(); ++i) {
        const auto& escores = previsoes[i];
        arquivo << "imagem," << i + 1 << ','
                << (max_element(escores.begin(), escores.end()) - escores.begin());
        for (float escore : escores) {
            arquivo << ',' << escore;
        }
        arquivo << '\n';
    }
    arquivo.close();
    if (!arquivo) {
        throw runtime_error("Não foi possível salvar a validação em " + string(caminho));
    }
}

#ifdef BARENN_CUDA
struct ResultadoCuda {
    array<double, epocas> perdas{};
    vector<Escores> previsoes;
    double tempo_treino;
};

ResultadoCuda executar_cuda(const DenseLayer& l1, const DenseLayer& l2,
                            const DenseLayer& l3, const vector<Amostra>& treino,
                            const vector<Amostra>& teste);
#endif

} // namespace Barenn

int main(int argc, char** argv) {
    if (argc != 1 && argc != 3) {
        cerr << "Uso: " << argv[0] << " [arquivo_treino arquivo_teste]\n";
        return 1;
    }
    const string arquivo_treino = argc == 3 ? argv[1] : "optdigits.tra";
    const string arquivo_teste = argc == 3 ? argv[2] : "optdigits.tes";

    try {
        const auto treino = Barenn::ler_dados(arquivo_treino);
        const auto teste = Barenn::ler_dados(arquivo_teste);
        if (filesystem::equivalent(arquivo_treino, arquivo_teste)) {
            throw runtime_error("Use arquivos distintos para treino e teste.");
        }

        // Rede densa com dimensões 64 -> 32 -> 16 -> 10.
        Barenn::DenseLayer l1(Barenn::entradas, Barenn::oculta1);
        Barenn::DenseLayer l2(Barenn::oculta1, Barenn::oculta2);
        Barenn::DenseLayer l3(Barenn::oculta2, Barenn::classes, true);
        using Barenn::epocas;
#ifdef BARENN_CUDA
        const auto cuda = Barenn::executar_cuda(l1, l2, l3, treino, teste);
        const auto& perdas = cuda.perdas;
        const auto segundos = cuda.tempo_treino;
#else
        using Barenn::taxa;
        vector<float> gradiente(Barenn::classes);
        array<double, epocas> perdas{};

        // A medição inclui forward, perda e backward de todas as épocas.
        const auto inicio = chrono::steady_clock::now();
        for (int epoca = 0; epoca < epocas; ++epoca) {
            double perda_total = 0;
            // Uma época percorre todo o conjunto na ordem do arquivo.
            for (const auto& amostra : treino) {
                const auto& saida1 = l1.Forward(amostra.imagem);
                const auto& saida2 = l2.Forward(saida1);
                const auto& escores = l3.Forward(saida2);
                perda_total += Barenn::perda(escores.data(), amostra.rotulo, &gradiente);

                // Propaga o gradiente da última camada até a primeira.
                // Cada Backward também atualiza os parâmetros da sua camada.
                const auto& grad3 = l3.Backward(saida2, gradiente, taxa);
                const auto& grad2 = l2.Backward(saida1, grad3, taxa);
                l1.Backward(amostra.imagem, grad2, taxa);
            }
            perdas[epoca] = perda_total / treino.size();
        }
        const chrono::duration<double> tempo = chrono::steady_clock::now() - inicio;

        const double segundos = tempo.count();
#endif

        // Imprime as métricas e roda a avaliação após encerrar o cronômetro.
        cout << fixed << setprecision(4)
             << "TREINO | " << treino.size() << " imagens\n";
        for (int epoca = 0; epoca < epocas; epoca += 5) {
            cout << "Epoca " << setw(2) << epoca + 1 << "/" << epocas
                 << " | perda media " << perdas[epoca] << "\n";
        }
        cout << "Tempo de treino " << segundos << " s\n";
#ifdef BARENN_CUDA
        const auto& previsoes = cuda.previsoes;
#else
        const auto previsoes = Barenn::prever_cpu(l1, l2, l3, teste);
#endif
        Barenn::registrar_validacao(perdas, previsoes);
        Barenn::avaliar(previsoes, teste);
    } catch (const exception& erro) {
        cerr << "Erro: " << erro.what() << "\n";
        return 1;
    }
}
