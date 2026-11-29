import { ApiRequestError, type ErrorKind } from "./http";

export interface FriendlyError {
  title: string;
  /** true when trying again later is expected to work (network, gateway, unavailable, timeout, provider). */
  temporary: boolean;
  /** true when the server may still be running what was requested (504 / client timeout): do not resubmit blindly. */
  mayStillBeRunning: boolean;
  kind: ErrorKind;
  detail: string;
  hint: string | null;
}

const TITLE: Record<ErrorKind, string> = {
  network: "A plataforma não está respondendo",
  offline: "Sem conexão com a internet",
  client_timeout: "A API demorou demais para responder",
  gateway: "A API não respondeu corretamente",
  unavailable: "Serviço temporariamente indisponível",
  timeout: "A operação demorou mais que o limite de tempo",
  busy: "Há muitas execuções na fila",
  validation: "A configuração tem um problema",
  data_unavailable: "Dados indisponíveis",
  not_found: "Não encontrado",
  provider: "O provedor de dados falhou",
  conflict: "Conflito com o estado atual",
  internal: "Erro interno inesperado",
  unknown: "Algo deu errado",
  unauthorized: "Sessão expirada",
  forbidden: "Sem permissão para esta ação",
  too_large: "O pedido é grande demais",
};

const TEMPORARY: ErrorKind[] = ["network", "offline", "client_timeout", "gateway", "unavailable", "timeout", "provider", "busy"];
const FIXED_DETAIL: Partial<Record<ErrorKind, string>> = {
  internal: "O servidor encontrou um erro ao processar o pedido.",
  network: "Não foi possível conectar à API.",
  offline: "O navegador está sem conexão.",
  client_timeout: "A API não respondeu a tempo.",
  gateway: "A API não respondeu corretamente.",
  unavailable: "O serviço não está disponível agora.",
  timeout: "O servidor não terminou a tempo.",
  busy: "A fila de execuções atingiu o limite.",
  unauthorized: "Sua sessão terminou ou não foi iniciada.",
  forbidden: "Esta operação altera dados compartilhados e exige uma conta de administrador.",
  too_large: "O pedido passa do tamanho máximo aceito para a sua conta.",
};

const HINT: Partial<Record<ErrorKind, string>> = {
  network: "Verifique se os serviços estão rodando (docker compose --profile full up) e tente de novo.",
  offline: "Verifique sua conexão e tente de novo. Nada foi perdido: a tela volta a carregar quando a conexão voltar.",
  client_timeout: "A resposta demorou mais que o esperado. Se você acabou de iniciar uma execução, ela pode ainda estar rodando: confira o Histórico antes de repetir.",
  gateway: "Um serviço intermediário recebeu uma resposta inválida da API ou não conseguiu alcançá-la. Costuma ser temporário (reinício ou sobrecarga): tente de novo em instantes.",
  unavailable: "O serviço está temporariamente indisponível (pode ser um limite do banco de dados ou reinício). Tente de novo em instantes.",
  timeout: "A operação pode ainda estar em execução no servidor. Não reenvie: confira o Histórico ou o status da tarefa antes de tentar de novo.",
  busy: "A fila de execuções está cheia. Aguarde algumas terminarem e tente de novo em cerca de um minuto.",
  provider: "Costuma ser temporário (rede ou limite de requisições do provedor). Tente de novo em alguns minutos.",
  internal: "O erro foi registrado no log da API com os detalhes técnicos. Tente de novo; se persistir, reporte.",
  unauthorized: "Entre de novo no site e volte a esta tela; nada foi perdido.",
  forbidden: "Peça a um administrador ou use outra conta.",
  too_large: "Reduza o arquivo ou a configuração e tente de novo.",
  data_unavailable: "Nada foi estimado ou preenchido no lugar: ajuste o período, os ativos ou importe o dado que falta.",
};

/** User-facing description of any error. ``action`` names what was being attempted, e.g.
 * "executar o estudo" -> "Não foi possível executar o estudo". */
export function friendly(error: unknown, action?: string): FriendlyError {
  const e = error instanceof ApiRequestError ? error : null;
  const kind: ErrorKind = e ? e.kind : "unknown";
  const raw = e ? e.message : error instanceof Error ? error.message : String(error ?? "");
  const detail = FIXED_DETAIL[kind] ?? raw; // never echo proxy pages / internals for infrastructure failures
  return {
    temporary: TEMPORARY.includes(kind),
    mayStillBeRunning: kind === "timeout" || kind === "client_timeout",
    title: action ? `Não foi possível ${action}` : TITLE[kind],
    kind,
    detail: action && kind !== "unknown" ? `${TITLE[kind]}: ${detail}` : detail,
    hint: e?.suggestion ?? HINT[kind] ?? null,
  };
}

const STORED_KIND: Record<string, ErrorKind> = {
  DataUnavailableError: "data_unavailable", ProviderError: "provider", ValidationError: "validation", NotFoundError: "not_found",
};

/** Erro gravado como texto numa tarefa / experimento que falhou (`job.error`, `experiment.error`): o backend grava
 * a mensagem técnica (inglês), às vezes prefixada pelo nome da exceção ("DataUnavailableError: No 1d data for X
 * between A and B."). Devolve título/categoria/sugestão em pt-BR; a mensagem original fica em `raw`. */
export function storedError(text: string): FriendlyError & { raw: string; missing: { symbol: string; start: string; end: string } | null } {
  const m = /^\s*([A-Za-z]+(?:Error|Exception)):\s*([\s\S]*)$/.exec(text);
  const msg = (m ? m[2] : text).trim();
  // engine 0.8.0: "DATA NOT AVAILABLE: no asset has data inside [a, b]: <motivos>" = NENHUM ativo tem dado (não um só);
  // a mensagem de um ativo ("No 1d data for X between ...") só vale quando é a mensagem inteira (âncora no início)
  const none = /^DATA NOT AVAILABLE: no asset has data inside \[(\d{4}-\d{2}-\d{2}), (\d{4}-\d{2}-\d{2})\]/.exec(msg);
  const nd = none ? null : /^No (\S+) data for (\S+) between (\d{4}-\d{2}-\d{2}) and (\d{4}-\d{2}-\d{2})/.exec(msg);
  const kind: ErrorKind = (m && STORED_KIND[m[1]]) ?? (nd || /DATA NOT AVAILABLE/i.test(msg) ? "data_unavailable" : "unknown");
  const missing = nd ? { symbol: nd[2], start: nd[3], end: nd[4] } : null;
  const detail = none ? `Nenhum ativo da configuração tem dados entre ${none[1]} e ${none[2]}.`
    : missing ? `${missing.symbol} não tem dados (${nd![1]}) entre ${missing.start} e ${missing.end}.` : msg;
  return { title: TITLE[kind], temporary: TEMPORARY.includes(kind), mayStillBeRunning: false, kind, detail, hint: HINT[kind] ?? null, raw: text, missing };
}
