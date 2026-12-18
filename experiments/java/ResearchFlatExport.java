import edu.dar.util.*;
import java.io.*;
import java.util.*;

/** Lossless instrumentation for both flat ABAC author releases. No mining edits. */
public class ResearchFlatExport {
  static String quote(String s) {
    return "\""+s.replace("\\","\\\\").replace("\"","\\\"").replace("\n","\\n").replace("\r","\\r").replace("\t","\\t")+"\"";
  }
  static String values(Collection<String> items) {
    List<String> sorted=new ArrayList<>(items);Collections.sort(sorted);
    List<String> encoded=new ArrayList<>();for(String s:sorted)encoded.add(quote(s));
    return "["+String.join(",",encoded)+"]";
  }
  static String atom(String side,String path,String op,String value,String other) {
    return "{\"side\":"+quote(side)+",\"path\":"+quote(path)+",\"op\":"+quote(op)+",\"value\":"+value+",\"other_path\":"+quote(other)+"}";
  }
  static void conditions(List<String> atoms,String side,Collection<AttrValConjunct> conditions) {
    for(AttrValConjunct c:conditions) {
      if(c.getRHS()!=null)atoms.add(atom(side,c.getLHS(),"in",values(c.getRHS()),""));
      else {
        List<String> sets=new ArrayList<>();
        for(HashSet<String> set:c.getRHSet())sets.add("{\"set\":"+values(set)+"}");
        Collections.sort(sets);
        atoms.add(atom(side,c.getLHS(),"superset_any","["+String.join(",",sets)+"]",""));
      }
    }
  }
  public static void write(Collection<Rule> rules,Config config,String path) throws Exception {
    List<String> encoded=new ArrayList<>();
    for(Rule r:rules) {
      List<String> atoms=new ArrayList<>();conditions(atoms,"subject",r.getUAE());conditions(atoms,"resource",r.getRAE());
      for(AttrAttrConjunct c:r.getCon()) {
        String op;
        switch(c.getOperator()) {
          case EQUALS:op="eq";break;
          case SUPSETEQ:op="superset";break;
          case IN:op="contains";break;
          case SUBSETEQ:
            boolean scalar=config.getUserAttrSet().get(c.getLHS()).getvType()==ValueType.Single;
            op=scalar?(config.getResourceAttrSet().get(c.getRHS()).getvType()==ValueType.Single?"eq":"elem_of"):"subset";break;
          default:throw new IllegalArgumentException("unknown native operator");
        }
        atoms.add(atom("constraint",c.getLHS(),op,"[]",c.getRHS()));
      }
      encoded.add("{\"language\":\"ABAC\",\"actions\":"+values(r.getOps())+",\"atoms\":["+String.join(",",atoms)+"],\"patterns\":[]}");
    }
    try(PrintWriter out=new PrintWriter(path)){out.println("["+String.join(",",encoded)+"]");}
  }
}
