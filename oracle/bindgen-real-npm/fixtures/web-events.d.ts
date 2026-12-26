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
