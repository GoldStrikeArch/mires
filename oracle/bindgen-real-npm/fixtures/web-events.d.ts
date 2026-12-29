export type OnChange = (value: string, event?: number) => void;

export interface CallbackDualOpts {
  label: string;
  onChange: OnChange;
  refetch: () => Promise<number>;
}

export interface Row {
  id: number;
}

export interface Query extends Promise<Row[]> {
  tag: string;
}

export interface MyReq extends Request {
  userId: string;
}

export interface MyRes extends Response {
  traceId: string;
}

export interface ApiRequestOptions extends RequestInit {
  endpoint: string;
  timeoutMs?: number;
  onDone: () => void;
}

export type PointerDownOutsideEvent = CustomEvent<{
  originalEvent: PointerEvent;
}>;

export interface DismissableLayerProps {
  disableOutsidePointerEvents?: boolean;
  onPointerDownOutside?: (event: PointerDownOutsideEvent) => void;
  onDone: () => void;
}

export declare function performRequest(options: ApiRequestOptions): Promise<Response>;
export declare function createDismissableLayer(props: DismissableLayerProps): void;
export declare function makeDualOpts(label: string): CallbackDualOpts;
export declare function fetchQuery(): Query;
export declare function inspectReq(req: MyReq): string;
export declare function inspectRes(res: MyRes): number;
