internal external interface HandleConfig {
    var rfId: String
    var noPanClassName: String
}

internal val StoreContext = createContext<Stores?>(null)
internal val HandleConfigContext = createContext<HandleConfig?>(null)
internal val NodeIdContext = createContext<String?>(null)
