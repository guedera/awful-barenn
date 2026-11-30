#include <cuda_runtime.h>

#define BARENN_CUDA
#include "barenn.cpp"

#include <limits>

namespace Barenn {
namespace {

void conferir(cudaError_t status, const char* operacao) {
    if (status != cudaSuccess) {
        throw runtime_error(string(operacao) + ": " + cudaGetErrorString(status));
    }
}

template<class T>
class DeviceBuffer {
    T* dados = nullptr;
    size_t tamanho;

public:
    explicit DeviceBuffer(size_t n) : tamanho(n) {
        conferir(cudaMalloc(reinterpret_cast<void**>(&dados), n * sizeof(T)),
                 "cudaMalloc");
    }

    ~DeviceBuffer() { cudaFree(dados); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return dados; }

    void enviar(const T* host) const {
        conferir(cudaMemcpy(dados, host, tamanho * sizeof(T), cudaMemcpyHostToDevice),
                 "cudaMemcpy host para device");
    }

    void receber(T* host) const {
        conferir(cudaMemcpy(host, dados, tamanho * sizeof(T), cudaMemcpyDeviceToHost),
                 "cudaMemcpy device para host");
    }
};

class Evento {
    cudaEvent_t evento{};

public:
    Evento() { conferir(cudaEventCreate(&evento), "cudaEventCreate"); }
    ~Evento() { cudaEventDestroy(evento); }
    Evento(const Evento&) = delete;
    Evento& operator=(const Evento&) = delete;

    void marcar() const { conferir(cudaEventRecord(evento), "cudaEventRecord"); }

    double desde(const Evento& inicio) const {
        conferir(cudaEventSynchronize(evento), "cudaEventSynchronize");
        float ms;
        conferir(cudaEventElapsedTime(&ms, inicio.evento, evento), "cudaEventElapsedTime");
        return ms / 1000.0;
    }
};

struct Camada {
    float* pesos;
    float* vieses;
};

struct Rede {
    Camada l1;
    Camada l2;
    Camada l3;
};

class CamadaDevice {
    DeviceBuffer<float> pesos;
    DeviceBuffer<float> vieses;

public:
    explicit CamadaDevice(const DenseLayer& host)
        : pesos(host.Weights().size()), vieses(host.Bias().size()) {}

    void enviar(const DenseLayer& host) const {
        pesos.enviar(host.Weights().data());
        vieses.enviar(host.Bias().data());
    }

    Camada dados() const { return {pesos.get(), vieses.get()}; }
};

vector<float> empacotar(const vector<Amostra>& dados) {
    vector<float> imagens;
    imagens.reserve(dados.size() * entradas);
    for (const auto& amostra : dados) {
        imagens.insert(imagens.end(), amostra.imagem.begin(), amostra.imagem.end());
    }
    return imagens;
}

#ifdef BARENN_CUDA_INITIAL
constexpr bool transposto = false;
#else
constexpr bool transposto = true;
#endif

template<int Entradas, int Saidas>
__device__ int indice_peso(int i, int j) {
    return transposto ? j * Saidas + i : i * Entradas + j;
}

template<int Entradas, int Saidas>
struct CamadaLocal {
    float pesos[Entradas * Saidas];
    float vieses[Saidas];

    __device__ Camada dados() { return {pesos, vieses}; }

    __device__ void carregar(Camada global) {
        for (int k = threadIdx.x; k < Entradas * Saidas; k += blockDim.x) {
            pesos[(k % Entradas) * Saidas + k / Entradas] = global.pesos[k];
        }
        if (threadIdx.x < Saidas) {
            vieses[threadIdx.x] = global.vieses[threadIdx.x];
        }
    }

    __device__ void gravar(Camada global) const {
        for (int k = threadIdx.x; k < Entradas * Saidas; k += blockDim.x) {
            global.pesos[k] = pesos[(k % Entradas) * Saidas + k / Entradas];
        }
        if (threadIdx.x < Saidas) {
            global.vieses[threadIdx.x] = vieses[threadIdx.x];
        }
    }
};

struct RedeLocal {
    CamadaLocal<entradas, oculta1> l1;
    CamadaLocal<oculta1, oculta2> l2;
    CamadaLocal<oculta2, classes> l3;

    __device__ Rede carregar(Rede global) {
        l1.carregar(global.l1);
        l2.carregar(global.l2);
        l3.carregar(global.l3);
        __syncthreads();
        return {l1.dados(), l2.dados(), l3.dados()};
    }

    __device__ void gravar(Rede global) const {
        l1.gravar(global.l1);
        l2.gravar(global.l2);
        l3.gravar(global.l3);
    }
};

constexpr int warp = 32;
constexpr int imagens_por_bloco = transposto ? 4 : 1;

template<int Entradas, int Saidas, bool Final>
__device__ void forward(Camada camada, const float* entrada, float* saida) {
    const int i = threadIdx.x % warp;
    if (i < Saidas) {
        float soma = camada.vieses[i];
        for (int j = 0; j < Entradas; ++j) {
            soma += entrada[j] * camada.pesos[indice_peso<Entradas, Saidas>(i, j)];
        }
        saida[i] = Final || soma > 0.0f ? soma : 0.0f;
    }
    __syncwarp();
}

template<int Entradas, int Saidas, bool Final, bool Propagar = true>
__device__ void backward(Camada camada, const float* entrada, const float* saida,
                         float* delta, float* grad_in) {
    const int i = threadIdx.x;
    if (i < Saidas && !Final && saida[i] <= 0.0f) {
        delta[i] = 0.0f;
    }
    __syncthreads();

    if constexpr (Propagar) {
        for (int j = i; j < Entradas; j += blockDim.x) {
            float soma = 0.0f;
            for (int k = 0; k < Saidas; ++k) {
                soma += delta[k] * camada.pesos[indice_peso<Entradas, Saidas>(k, j)];
            }
            grad_in[j] = soma;
        }
        __syncthreads();
    }

    if (i < Saidas) {
        camada.vieses[i] -= taxa * delta[i];
    }
    if constexpr (transposto) {
        for (int k = i; k < Entradas * Saidas; k += blockDim.x) {
            camada.pesos[k] -= taxa * (delta[k % Saidas] * entrada[k / Saidas]);
        }
    } else if (i < Saidas) {
        const float d = delta[i];
        for (int j = 0; j < Entradas; ++j) {
            camada.pesos[indice_peso<Entradas, Saidas>(i, j)] -= taxa * (d * entrada[j]);
        }
    }
    __syncthreads();
}

struct Ativacoes {
    float l1[oculta1];
    float l2[oculta2];
    float l3[classes];
};

__device__ void prever(Rede rede, const float* entrada, Ativacoes& a) {
    forward<entradas, oculta1, false>(rede.l1, entrada, a.l1);
    forward<oculta1, oculta2, false>(rede.l2, a.l1, a.l2);
    forward<oculta2, classes, true>(rede.l3, a.l2, a.l3);
}

__global__ void treinar_epoca(Rede global, const float* imagens, const int* rotulos,
                              int quantidade, double* perdas, int epoca) {
    __shared__ Ativacoes a;
    __shared__ float delta1[oculta1];
    __shared__ float delta2[oculta2];
    __shared__ float delta3[classes];
    Rede rede = global;
#ifndef BARENN_CUDA_INITIAL
    __shared__ RedeLocal compartilhada;
    rede = compartilhada.carregar(global);
#endif

    const int i = threadIdx.x;
    double total = 0.0;
    for (int n = 0; n < quantidade; ++n) {
        const float* entrada = imagens + static_cast<size_t>(n) * entradas;
        prever(rede, entrada, a);

        if (i < classes) {
            delta3[i] = a.l3[i] - (i == rotulos[n] ? 1.0f : 0.0f);
        }
        if (i == 0) {
            float perda_amostra = 0.0f;
            for (int k = 0; k < classes; ++k) {
                const float erro = a.l3[k] - (k == rotulos[n] ? 1.0f : 0.0f);
                perda_amostra += 0.5f * erro * erro;
            }
            total += perda_amostra;
        }

        backward<oculta2, classes, true>(rede.l3, a.l2, a.l3, delta3, delta2);
        backward<oculta1, oculta2, false>(rede.l2, a.l1, a.l2, delta2, delta1);
        backward<entradas, oculta1, false, false>(rede.l1, entrada, a.l1, delta1,
                                                 nullptr);
    }
    if (i == 0) {
        perdas[epoca] = total / quantidade;
    }
#ifndef BARENN_CUDA_INITIAL
    compartilhada.gravar(global);
#endif
}

__global__ void inferir(Rede global, const float* imagens, float* escores,
                        size_t quantidade) {
    __shared__ Ativacoes ativacoes[imagens_por_bloco];
    Rede rede = global;
#ifndef BARENN_CUDA_INITIAL
    __shared__ RedeLocal compartilhada;
    rede = compartilhada.carregar(global);
#endif
    const int grupo = threadIdx.x / warp;
    const size_t n = static_cast<size_t>(blockIdx.x) * imagens_por_bloco + grupo;
    if (n >= quantidade) {
        return;
    }
    Ativacoes& a = ativacoes[grupo];
    prever(rede, imagens + n * entradas, a);
    const int i = threadIdx.x % warp;
    if (i < classes) {
        escores[n * classes + i] = a.l3[i];
    }
}

} // namespace

ResultadoCuda executar_cuda(const DenseLayer& l1, const DenseLayer& l2,
                            const DenseLayer& l3, const vector<Amostra>& treino,
                            const vector<Amostra>& teste) {
    if (treino.size() > static_cast<size_t>(numeric_limits<int>::max()) ||
        teste.size() > static_cast<size_t>(numeric_limits<int>::max())) {
        throw runtime_error("Quantidade de amostras fora do limite CUDA.");
    }

    const auto x_treino = empacotar(treino);
    const auto x_teste = empacotar(teste);
    vector<int> rotulos;
    rotulos.reserve(treino.size());
    for (const auto& amostra : treino) {
        rotulos.push_back(amostra.rotulo);
    }
    ResultadoCuda resultado{};
    resultado.previsoes.resize(teste.size());
    vector<float> escores(teste.size() * classes);

    const CamadaDevice d1(l1), d2(l2), d3(l3);
    const Rede rede{d1.dados(), d2.dados(), d3.dados()};
    const DeviceBuffer<float> treino_gpu(x_treino.size()), teste_gpu(x_teste.size());
    const DeviceBuffer<int> rotulos_gpu(rotulos.size());
    const DeviceBuffer<double> perdas_gpu(epocas);
    const DeviceBuffer<float> escores_gpu(escores.size());

    Evento inicio, enviado, treinado, inferido, recebido;
    inicio.marcar();
    d1.enviar(l1);
    d2.enviar(l2);
    d3.enviar(l3);
    treino_gpu.enviar(x_treino.data());
    teste_gpu.enviar(x_teste.data());
    rotulos_gpu.enviar(rotulos.data());
    enviado.marcar();
    for (int epoca = 0; epoca < epocas; ++epoca) {
        treinar_epoca<<<1, warp>>>(rede, treino_gpu.get(), rotulos_gpu.get(),
                                 static_cast<int>(treino.size()), perdas_gpu.get(), epoca);
        conferir(cudaGetLastError(), "treinar_epoca");
    }
    treinado.marcar();
    const auto blocos = (teste.size() + imagens_por_bloco - 1) / imagens_por_bloco;
    inferir<<<static_cast<unsigned>(blocos), warp * imagens_por_bloco>>>(
        rede, teste_gpu.get(), escores_gpu.get(), teste.size());
    conferir(cudaGetLastError(), "inferir");
    inferido.marcar();
    perdas_gpu.receber(resultado.perdas.data());
    escores_gpu.receber(escores.data());
    recebido.marcar();

    resultado.tempo_treino = treinado.desde(enviado);
    for (size_t n = 0; n < teste.size(); ++n) {
        copy_n(escores.data() + n * classes, classes, resultado.previsoes[n].begin());
    }
    if (getenv("BARENN_PROFILE")) {
        cerr << "H2D CUDA (s) " << enviado.desde(inicio)
             << "\nInferencia CUDA (s) " << inferido.desde(treinado)
             << "\nD2H CUDA (s) " << recebido.desde(inferido) << '\n';
    }
    return resultado;
}

} // namespace Barenn
